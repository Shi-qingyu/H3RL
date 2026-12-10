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

"""ParetoSlider conditioning for the shared MiniMax H3 timestep embedding."""

from contextlib import ExitStack, contextmanager

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn
from torch.nn import functional as F

from verl_omni.pipelines.minimax_h3_diffusion_nft.preference import validate_preference_weights


def _features(weights):
    phase = weights.float() * torch.pi
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


class H3PreferenceProjector(nn.Module, BaseTunerLayer):
    """A two-layer preference MLP for each NFT policy, selected and exported with its PEFT adapter."""

    adapter_layer_names = ("lora_A", "lora_B")

    def __init__(self, hidden_width: int, time_dim: int, device):
        super().__init__()
        self.base_layer = nn.Identity()
        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()
        for policy in ("default", "old"):
            self.lora_A[policy] = nn.Linear(6, hidden_width, bias=False, device=device, dtype=torch.float32)
            self.lora_B[policy] = nn.Linear(hidden_width, time_dim, bias=False, device=device, dtype=torch.float32)
            nn.init.zeros_(self.lora_B[policy].weight)
        self.set_adapter("default")

    def forward(self, embedding, weights):
        """Apply the active policy's residual to every distinct timestep in the packed sequence."""
        if self.disable_adapters or self.active_adapters == ["reference"]:
            return self.base_layer(embedding)
        (policy,) = self.active_adapters
        first, second = self.lora_A[policy], self.lora_B[policy]
        with torch.autocast(device_type=embedding.device.type, enabled=False):
            features = _features(weights.to(embedding.device)).to(first.weight.dtype)
            delta = second(F.silu(first(features)))
        return embedding + delta.to(embedding.dtype)


def split_preference_projector(tensors):
    """Extract a complete MLP from a selected adapter's full payload before native LoRA name mapping."""
    prefix = "time_embedder.preference_projector."
    remaining = {}
    factors = {}
    for key, tensor in tensors.items():
        name = key.removeprefix("transformer.").removeprefix("base_model.model.")
        if name.startswith(prefix):
            factors[name.removeprefix(prefix)] = tensor
        else:
            remaining[key] = tensor
    if set(factors) != {"lora_A.weight", "lora_B.weight"}:
        raise ValueError("ParetoNFT requires both preference projector factors in the synchronized adapter.")
    first, second = factors["lora_A.weight"], factors["lora_B.weight"]
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != 6 or first.shape[0] != second.shape[1]:
        raise ValueError(f"Incompatible H3 preference projector factors: {first.shape}, {second.shape}.")
    return remaining, (first, second)


@contextmanager
def native_preference_condition(pipeline, request, factors):
    """Condition every denoising step and CFG branch in this single H3 request; return its replay weights."""
    weights = validate_preference_weights((request.sampling_params.extra_args or {}).get("preference_weights"))
    if factors is None:
        raise ValueError("The H3 ParetoNFT policy has not loaded its preference projector.")
    delta = None

    def condition(_module, _args, embedding):
        nonlocal delta
        if delta is None or delta.device != embedding.device or delta.dtype != embedding.dtype:
            first, second = (factor.to(device=embedding.device, dtype=torch.float32) for factor in factors)
            with torch.autocast(device_type=embedding.device.type, enabled=False):
                features = _features(torch.tensor(weights, device=embedding.device))
                delta = F.linear(F.silu(F.linear(features, first)), second).to(embedding.dtype)
        return embedding + delta

    with ExitStack() as stack:
        for name in pipeline._dit_modules:
            transformer = getattr(pipeline, name)
            stack.enter_context(transformer.time_embedder.register_forward_hook(condition))
        yield weights
