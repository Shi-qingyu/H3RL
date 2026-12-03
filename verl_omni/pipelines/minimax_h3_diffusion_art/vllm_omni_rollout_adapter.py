# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MiniMax H3 ODE rollout with cached states and velocities for DiffusionART."""

from dataclasses import replace
from typing import Any

import torch
from vllm_omni.diffusion.models.minimax_h3.time_request import minimax_h3_time_shift_sigmas

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    AUDIO_ROW_WIDTH,
    VIDEO_ROW_WIDTH,
    h3_velocity_to_flow_match,
    pack_video_audio_rows,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.model_base import VllmOmniPipelineBase


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="diffusion_art")
class MiniMaxH3DiffusionARTPipeline(MiniMaxH3DiffusionNFTPipeline):
    """Record the native H3 denoiser's input and output before each Euler transition."""

    supports_request_batch = False
    _art_trajectory: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def diffuse(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._art_trajectory is not None
            or kwargs.get("temporal_offset")
            or kwargs.get("media_time_origin") is not None
        ):
            raise ValueError("H3 ART requires a single ODE trajectory per sample; continuation is unsupported.")
        if any(
            kwargs.get(key) is not None
            for key in ("locked_audio_rows", "video_edit_clean_rows", "audio_edit_clean_rows")
        ):
            raise ValueError("H3 ART supports reference-conditioned video editing with freely generated target rows.")

        sigmas = torch.tensor(
            [
                minimax_h3_time_shift_sigmas(
                    num_steps=kwargs["num_steps"], shift_scale=kwargs[key], base_schedule=kwargs.get("base_schedule")
                )
                for key in ("video_shift", "audio_shift")
            ],
            dtype=torch.float32,
        ).T.contiguous()
        video_rows = kwargs["latent_t"] * (kwargs["latent_h"] // 2) * (kwargs["latent_w"] // 2)
        audio_rows = 2 * kwargs["audio_t"]
        feature_sizes = torch.tensor([[video_rows * VIDEO_ROW_WIDTH, audio_rows * AUDIO_ROW_WIDTH]])
        states = torch.empty((1, len(sigmas), int(feature_sizes.sum())), dtype=torch.float32, device="cpu")
        velocities = torch.empty_like(states[:, :-1])
        step = 0

        def capture(_model, _args, inputs, output):
            nonlocal step
            if step >= velocities.shape[1]:
                raise RuntimeError("H3 ART received more denoiser calls than the sigma schedule declares.")
            # All reference rows precede the generated rows in both H3 stream layouts.
            video_positions = inputs["img_pos_info"]["position_ids"][-video_rows:]
            audio_positions = inputs["audio_pos_info"]["position_ids"][-audio_rows:]
            state = pack_video_audio_rows(inputs["x"][0, video_positions], inputs["audio_x"][0, audio_positions])
            velocity = pack_video_audio_rows(output[0][-video_rows:], output[1][-audio_rows:])
            states[:, step].copy_(state.detach())
            velocities[:, step].copy_(h3_velocity_to_flow_match(velocity.detach()))
            step += 1

        transformer = self._transformer_for_task(kwargs["task"])
        with transformer.register_forward_hook(capture, with_kwargs=True):
            video_latent, audio_latent = super().diffuse(**kwargs)
        if step != velocities.shape[1]:
            raise RuntimeError(f"H3 ART captured {step} denoiser calls for {velocities.shape[1]} transitions.")
        self._art_trajectory = states, velocities, sigmas[:-1].unsqueeze(0), feature_sizes
        return video_latent, audio_latent

    def forward(self, request: Any):
        """Attach the joint trajectory alongside the native media and H3 conditioning."""
        self._art_trajectory = None
        try:
            output = super().forward(request)
            if self._art_trajectory is None:
                if output.aborted or output.error is not None:
                    return output
                raise RuntimeError("H3 ART rollout produced no ODE trajectory.")
            states, velocities, sigmas, feature_sizes = self._art_trajectory
            metadata = output.output["metadata"]
            rl = dict(metadata["rl"])
            states[:, -1].copy_(rl.pop("latents_clean"))
            timesteps = rl.pop("train_timesteps")
            rl.update(art_old_velocity=velocities, art_sigmas=sigmas, art_feature_sizes=feature_sizes)
            return replace(
                output,
                output={**output.output, "metadata": {**metadata, "rl": rl}},
                trajectory_latents=states,
                trajectory_timesteps=timesteps,
            )
        finally:
            self._art_trajectory = None
            self._nft_capture = None
