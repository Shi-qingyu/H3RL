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

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

from verl_omni.pipelines.minimax_h3_diffusion_art import MiniMaxH3DiffusionART, MiniMaxH3DiffusionARTPipeline
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import TEXT_TAG
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy


class _Velocity(torch.nn.Module):
    """Depend on the target, anchors and actual per-row native timesteps."""

    def forward(self, **kwargs):
        if "x" in kwargs:
            times = kwargs["unique_timesteps"][kwargs["inverse_indices"]]
            video_pos = kwargs["img_pos_info"]["position_ids"]
            audio_pos = kwargs["audio_pos_info"]["position_ids"]
            video = kwargs["x"][0, video_pos]
            audio = kwargs["audio_x"][0, audio_pos]
            return video + video.mean() + times[video_pos, None], audio + audio.mean() + times[audio_pos, None]
        times = kwargs["timestep"][kwargs["timestep_indices"]]
        video = kwargs["hidden_states"]
        audio = kwargs["audio_hidden_states"]
        return (
            video + video.mean() + times[kwargs["video_indices"], None],
            audio + audio.mean() + times[kwargs["audio_indices"], None],
        )


@pytest.mark.parametrize("task", ["t2va", "fl2va", "ref2va"])
def test_h3_native_ode_rollout_replays_each_velocity_and_modality_timestep(monkeypatch, task):
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3Pipeline", "diffusion_art") is MiniMaxH3DiffusionART
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "diffusion_art") is MiniMaxH3DiffusionARTPipeline
    pipeline = object.__new__(MiniMaxH3DiffusionARTPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.transformer = _Velocity()
    pipeline.default_video_shift = 12.0
    pipeline.set_progress_bar_config(disable=True)

    def generate(self, request):
        self.diffuse(
            task=task,
            text_embeddings=torch.ones(3, 8),
            text_tags=torch.full((3,), TEXT_TAG),
            seed=7,
            latent_t=2,
            latent_h=4,
            latent_w=4,
            audio_t=2,
            num_frames=5,
            num_steps=4,
            video_shift=12.0,
            audio_shift=3.0,
            base_schedule=None,
            visual_condition=None if task == "t2va" else torch.full((4, 96), 2.0),
            visual_condition_shape=None if task == "t2va" else (1, 4, 4),
            keyframe_frame_indices=[0] if task == "fl2va" else None,
            audio_condition=torch.full((2, 32), 3.0) if task == "ref2va" else None,
            ref_audio_t=1 if task == "ref2va" else None,
            ref_blocks=[{"kind": "video_audio", "latent_t": 1, "latent_h": 4, "latent_w": 4, "ref_audio_t": 1}]
            if task == "ref2va"
            else None,
        )
        return DiffusionOutput(output=(torch.zeros(1, 5, 8, 8, 3, dtype=torch.uint8), torch.zeros(1, 2, 160)))

    monkeypatch.setattr(MiniMaxH3Pipeline, "forward", generate)
    requested = ["video_preview", "audio", "video_latent", "audio_latent"]
    request = SimpleNamespace(
        request_id="art-replay",
        prompts=["video edit"],
        sampling_params=OmniDiffusionSamplingParams(
            num_outputs_per_prompt=1, frame_rate=24, output_type="pt", extra_args={"requested_outputs": requested}
        ),
    )
    output = pipeline.forward(request)
    metadata = output.output["metadata"]
    response = OmniRequestOutput.from_diffusion(
        request_id=request.request_id,
        images=[],
        multimodal_output={"metadata": metadata, **output.output["payload"]},
        trajectory_latents=output.trajectory_latents,
        trajectory_timesteps=output.trajectory_timesteps,
        final_output_type="video",
    )
    config = SimpleNamespace(architecture="MiniMaxH3Pipeline", algorithm="diffusion_art")
    strategy = DiffusionStrategy(SimpleNamespace(global_steps=1, model_config=config))
    result = strategy.process_output(
        response, None, {"output_type": "pt", "requested_outputs": requested, "logprobs": False}
    )
    assert result.log_probs is None
    assert set(result.artifacts) == set(requested)
    for name in requested:
        torch.testing.assert_close(result.artifacts[name].data, output.output["payload"]["video"][0][name])
    fields = result.extra_fields
    replay = TensorDict(
        {
            **{key: fields[key].unsqueeze(0) for key in metadata["rl"]},
            "all_latents": fields["all_latents"].unsqueeze(0),
            "train_timesteps": fields["all_timesteps"].unsqueeze(0),
        },
        batch_size=[1],
    )
    sigmas = replay["art_sigmas"]
    torch.testing.assert_close(replay["train_timesteps"], sigmas[:, :, 0] * 1000.0)
    assert not torch.equal(sigmas[:, :, 0], sigmas[:, :, 1])
    split = replay["art_feature_sizes"][0].tolist()
    for step in range(sigmas.shape[1]):
        current, time, _ = MiniMaxH3DiffusionART.prepare_training_inputs(replay, step, None)
        inputs, _ = MiniMaxH3DiffusionART.prepare_model_inputs(
            None,
            None,
            current,
            time,
            **metadata["prompt_embeddings"],
            negative_prompt_embeds=None,
            negative_prompt_embeds_mask=None,
            micro_batch=replay,
            step=step,
        )
        velocity = MiniMaxH3DiffusionART.forward(pipeline.transformer, None, inputs)
        torch.testing.assert_close(velocity, replay["art_old_velocity"][:, step])
        next_sigma = sigmas[:, step + 1] if step + 1 < sigmas.shape[1] else torch.zeros_like(sigmas[:, step])
        dt = (next_sigma - sigmas[:, step]).repeat_interleave(torch.tensor(split), dim=-1)
        torch.testing.assert_close(current + dt * velocity, replay["all_latents"][:, step + 1], rtol=1e-5, atol=1e-5)
