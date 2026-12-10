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
"""MiniMax H3 agent loop for token-id-native raw-text prompts."""

from typing import Any

from verl.experimental.agent_loop.agent_loop import register
from verl.utils.tokenizer import normalize_token_ids

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import MINIMAX_H3_TOKEN_ID_NATIVE_KEY, messages_to_text
from verl_omni.pipelines.minimax_h3_diffusion_nft.preference import (
    sample_preference_weights,
    validate_preference_weights,
)

__all__ = ["MiniMaxH3DiffusionSingleTurnAgentLoop", "MiniMaxH3ParetoNFTAgentLoop"]


@register("minimax_h3_diffusion_single_turn_agent")
class MiniMaxH3DiffusionSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Tokenize H3 prompts verbatim and preserve raw reference media."""

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        """Mark IDs so the H3 rollout can reject generic chat-template tokens."""
        sampling_params = {**sampling_params, MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True}
        shape = (kwargs.get("extra_info") or {}).get("rollout_shape")
        if shape is not None:
            if not isinstance(shape, dict) or set(shape) != {"num_frames", "height", "width", "frame_rate"}:
                raise ValueError("H3 rollout_shape requires num_frames, height, width and frame_rate.")
            if any(type(shape[key]) is not int or shape[key] <= 0 for key in ("num_frames", "height", "width")):
                raise ValueError("H3 per-sample frame count and canvas must be positive integers.")
            if shape["num_frames"] % 17 != 5 or shape["height"] % 32 or shape["width"] % 32:
                raise ValueError("H3 per-sample shapes require 17n+5 frames and a canvas divisible by 32.")
            if shape["frame_rate"] != 24:
                raise ValueError("H3 per-sample video editing requires 24 FPS.")
            sampling_params.update(shape)
        return await super().run(sampling_params, **kwargs)

    async def process_multi_modal_info(self, messages: list[dict]) -> dict[str, list[Any]]:
        """Keep H3 reference paths and waveforms in their upstream input format."""
        media: dict[str, list[Any]] = {"images": [], "videos": [], "audios": []}
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                media_type = item.get("type")
                if media_type == "image":
                    media["images"].append(item["image"])
                elif media_type == "video":
                    video = item["video"]
                    start = item.get("start_time_seconds")
                    media["videos"].append(video if start is None else {"path": video, "start_time_seconds": start})
                elif media_type == "audio":
                    media["audios"].append(item["audio"])
        return {key: values for key, values in media.items() if values}

    async def _tokenize_raw_text(self, messages: list[dict] | str) -> list[int]:
        """Return raw H3 text IDs without applying a chat template."""
        text = messages_to_text(messages)
        if not text:
            raise ValueError("MiniMax H3 requires a non-empty text prompt.")
        prompt_length = self.rollout_config.prompt_length
        tokenized = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=prompt_length,
                add_special_tokens=False,
            )["input_ids"],
        )
        return normalize_token_ids(tokenized)

    async def ct_build_initial_tokens(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> list[int]:
        """Override verl's Continuous Token entry point with H3 raw-text IDs."""
        del tools, images, videos, audios
        return await self._tokenize_raw_text(messages)

    async def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        remove_system_prompt: bool = False,
    ) -> list[int]:
        """Keep the legacy entry point aligned with Continuous Token behavior."""
        del tools, images, videos, audios, mm_processor_kwargs, remove_system_prompt
        return await self._tokenize_raw_text(messages)


@register("minimax_h3_pareto_nft_agent")
class MiniMaxH3ParetoNFTAgentLoop(MiniMaxH3DiffusionSingleTurnAgentLoop):
    """Condition all rollouts for a source/instruction group on the same reward preference."""

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        """Use fixed per-row or request weights when supplied, otherwise sample them for this group."""
        sampling_params = dict(sampling_params)
        extra_args = dict(sampling_params.get("extra_args") or {})
        info = kwargs.get("extra_info") or {}
        request_weights = sampling_params.pop("preference_weights", None)
        weights = info.get("preference_weights")
        if weights is None:
            weights = request_weights if request_weights is not None else extra_args.get("preference_weights")
        if weights is None:
            # The trainer's uid is shared by repeats. V6's sample_id also stays stable across restarts.
            group = info.get("sample_id") or kwargs.get("uid")
            if group is None:
                raise ValueError("Sampling H3 preference_weights requires extra_info.sample_id or a rollout group uid.")
            step = sampling_params.get("global_steps") or 0
            weights = sample_preference_weights(str(group), int(step), int(self.rollout_config.seed or 0))
        extra_args["preference_weights"] = validate_preference_weights(weights)
        sampling_params["extra_args"] = extra_args
        return await super().run(sampling_params, **kwargs)
