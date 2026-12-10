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

"""Preference-conditioned MiniMax H3 DiffusionNFT actor."""

from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.utils.config import resolve_lora_config

from .conditioning import H3PreferenceProjector


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="pareto_nft")
class MiniMaxH3ParetoNFT(MiniMaxH3DiffusionNFT):
    """Inject the rollout preference into H3's shared pre-AdaLN time embedding."""

    @classmethod
    def validate_lora_config(cls, model_config):
        super().validate_lora_config(model_config)
        settings = resolve_lora_config(model_config)
        if settings.rank <= 0 or settings.merge or not {"default", "old"}.issubset(settings.adapters):
            raise ValueError("H3 ParetoNFT requires separate default and old LoRA adapters with lora.merge=False.")

    @classmethod
    def configure_policy_adapters(cls, module, model_config):
        time_embedder = module.time_embedder
        time_embedder.preference_projector = H3PreferenceProjector(
            model_config.lora_rank, module.config.time_embed_dim, next(time_embedder.parameters()).device
        )

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config,
        latents,
        timesteps,
        prompt_embeds,
        prompt_embeds_mask,
        negative_prompt_embeds,
        negative_prompt_embeds_mask,
        micro_batch,
        step,
    ):
        inputs, negative = super().prepare_model_inputs(
            module,
            model_config,
            latents,
            timesteps,
            prompt_embeds,
            prompt_embeds_mask,
            negative_prompt_embeds,
            negative_prompt_embeds_mask,
            micro_batch,
            step,
        )
        weights = micro_batch["preference_weights"]
        if weights.shape != (latents.shape[0], 3):
            raise ValueError("H3 ParetoNFT replay requires one three-axis preference vector per sample.")
        inputs["preference_weights"] = weights
        return inputs, negative

    @staticmethod
    def _forward_sample(module, inputs, model_inputs, index):
        weights = model_inputs["preference_weights"][index]

        def condition(embedder, _args, embedding):
            return embedder.preference_projector(embedding, weights)

        # This runs inside the root FSDP forward. Checkpointed blocks retain the resulting temb for recomputation.
        with module.time_embedder.register_forward_hook(condition):
            return MiniMaxH3DiffusionNFT._forward_sample(module, inputs, model_inputs, index)
