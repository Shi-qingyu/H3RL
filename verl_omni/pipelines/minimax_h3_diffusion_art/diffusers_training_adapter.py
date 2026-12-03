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
"""Replay cached MiniMax H3 audio/video ODE states for DiffusionART."""

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
    MINIMAX_H3_IMGVID_COND_TIMESTEP,
)

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    build_layout_from_meta,
    build_ref2va_layout_from_meta,
    build_row_timesteps,
    h3_ulysses_forward,
    h3_velocity_to_flow_match,
    keyframe_indices_to_anchors,
    pack_video_audio_rows,
    split_dual_velocity,
    unpack_video_audio_rows,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionModelConfig


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="diffusion_art")
class MiniMaxH3DiffusionART(MiniMaxH3DiffusionNFT):
    """Run the actor on paired video/audio states at their original modality timesteps."""

    @classmethod
    def prepare_training_inputs(cls, micro_batch: TensorDict, step: int, scheduler):
        return micro_batch["all_latents"][:, step], micro_batch["train_timesteps"][:, step], {}

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        negative_prompt_embeds: torch.Tensor | None,
        negative_prompt_embeds_mask: torch.Tensor | None,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, None]:
        # The native H3 DiT takes the clean fraction. Audio and video follow different shifted grids.
        native_times = (1.0 - micro_batch["art_sigmas"][:, step].float()).tolist()
        metadata = micro_batch["latent_meta"].tolist()
        video_counts = micro_batch["condition_video_row_count"].flatten().tolist()
        audio_counts = (
            micro_batch["condition_audio_row_count"].flatten().tolist()
            if "condition_audio_row_count" in micro_batch
            else [0] * len(metadata)
        )
        lengths = (
            prompt_embeds_mask.long().sum(dim=1).tolist()
            if prompt_embeds_mask is not None
            else [prompt_embeds.shape[1]] * len(metadata)
        )
        samples = []
        for index, (meta, text_length, (video_time, audio_time)) in enumerate(
            zip(metadata, lengths, native_times, strict=True)
        ):
            tags = micro_batch["prompt_token_tags"][index, :text_length]
            if "ref_block_meta" in micro_batch:
                layout = build_ref2va_layout_from_meta(
                    meta,
                    text_length,
                    micro_batch["ref_block_meta"][index],
                    int(micro_batch["ref_block_count"][index].item()),
                    tags,
                )
            else:
                anchors = keyframe_indices_to_anchors(micro_batch["keyframe_frame_indices"][index].tolist())
                layout = build_layout_from_meta(meta, text_length, keyframe_anchors=anchors, text_token_tags=tags)
            positions, tags, video_indices, audio_indices, text_indices, video_prefix, audio_prefix = layout
            if (video_prefix, audio_prefix) != (video_counts[index], audio_counts[index]):
                raise ValueError("H3 ART reference row counts differ from the rollout layout.")
            video, audio = unpack_video_audio_rows(latents[index : index + 1], meta[0], meta[1])
            if video_prefix:
                video = torch.cat((micro_batch["condition_video_rows"][index : index + 1, :video_prefix], video), dim=1)
            if audio_prefix:
                audio = torch.cat((micro_batch["condition_audio_rows"][index : index + 1, :audio_prefix], audio), dim=1)
            times, time_indices = build_row_timesteps(
                video_indices,
                audio_indices,
                video_prefix,
                audio_prefix,
                text_length,
                video_time,
                audio_time,
                max(video_time, MINIMAX_H3_IMGVID_COND_TIMESTEP),
                max(audio_time, MINIMAX_H3_AUDIO_REF_COND_TIMESTEP),
            )
            kwargs = {
                "hidden_states": video,
                "audio_hidden_states": audio,
                "encoder_hidden_states": prompt_embeds[index : index + 1, :text_length],
                "timestep": times.to(latents.device),
                "timestep_indices": time_indices.to(latents.device),
                "token_tags": tags.to(latents.device),
                "position_ids": positions.to(latents.device),
                "video_indices": video_indices.to(latents.device),
                "audio_indices": audio_indices.to(latents.device),
                "text_indices": text_indices.to(latents.device),
                "return_dict": False,
            }
            samples.append((kwargs, video_prefix, audio_prefix))
        return {"samples": samples, "sp_size": tu.get_non_tensor_data(micro_batch, "sp_size", default=1)}, None

    @classmethod
    def forward(cls, module, model_config: DiffusionModelConfig, model_inputs: dict, negative_model_inputs=None):
        predictions = []
        for kwargs, video_prefix, audio_prefix in model_inputs["samples"]:
            result = h3_ulysses_forward(module, kwargs, model_inputs["sp_size"])
            video, audio = split_dual_velocity(result)
            predictions.append(pack_video_audio_rows(video[:, video_prefix:], audio[:, audio_prefix:]))
        return h3_velocity_to_flow_match(torch.cat(predictions))
