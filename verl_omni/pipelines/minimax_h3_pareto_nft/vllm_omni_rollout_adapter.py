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

"""Online rollouts from the preference-conditioned old policy."""

from dataclasses import replace

import torch

from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

from .conditioning import native_preference_condition, split_preference_projector


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="pareto_nft")
class MiniMaxH3ParetoNFTPipeline(MiniMaxH3DiffusionNFTPipeline):
    """Sample one prompt/preference group member and retain its policy condition for actor replay."""

    supports_request_batch = False
    _preference_factors = None

    def map_lora_update_to_engine(self, tensors, peft_config):
        tensors, factors = split_preference_projector(tensors)
        result = super().map_lora_update_to_engine(tensors, peft_config)
        self._preference_factors = tuple(weight.detach().clone() for weight in factors)
        return result

    def forward(self, request):
        with native_preference_condition(self, request, self._preference_factors) as weights:
            output = super().forward(request)
        if output.aborted or output.error is not None:
            return output
        metadata = output.output["metadata"]
        rl = {**metadata["rl"], "preference_weights": torch.tensor([weights], dtype=torch.float32)}
        return replace(output, output={**output.output, "metadata": {**metadata, "rl": rl}})
