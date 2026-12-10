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

"""H3 ParetoNFT conditioning across adapter switching, actor replay and rollout export."""

from types import SimpleNamespace

import pytest
import torch
from diffusers import MiniMaxH3Transformer3DModel
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from vllm_omni.diffusion.data import DiffusionOutput

from tests.workers.test_minimax_h3_context_parallel_on_cpu import _TINY_H3, _layout_inputs
from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.minimax_h3_pareto_nft import MiniMaxH3ParetoNFT, MiniMaxH3ParetoNFTPipeline
from verl_omni.pipelines.minimax_h3_pareto_nft.conditioning import (
    native_preference_condition,
    split_preference_projector,
)
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.workers.engine.lora_adapter_mixin import LoRAAdapterMixin


def _actor():
    model = MiniMaxH3Transformer3DModel(**_TINY_H3).float()
    model.set_attention_backend("native")
    model.requires_grad_(False)
    for name in ("default", "old", "reference"):
        model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_q"]), adapter_name=name)
    MiniMaxH3ParetoNFT.configure_policy_adapters(model, SimpleNamespace(lora_rank=4))
    model.set_adapter("default")
    return model


def test_old_rollout_projector_matches_actor_and_reference_keeps_sft():
    torch.manual_seed(17)
    model = _actor()
    engine = LoRAAdapterMixin()
    engine.module = model
    projector = model.time_embedder.preference_projector
    embedding = torch.randn(2, _TINY_H3["time_embed_dim"])
    left = torch.tensor([1.0, 0.0, 0.0])
    right = torch.tensor([0.0, 1.0, 0.0])
    torch.testing.assert_close(projector(embedding, left), embedding)
    with torch.no_grad():
        projector.lora_B["default"].weight.normal_()
    engine.copy_adapter("default", "old")
    with torch.no_grad():
        projector.lora_B["default"].weight.mul_(0.5)
    engine.ema_update_adapter("default", "old", 0.25)
    saved = get_peft_model_state_dict(model, adapter_name="old")
    backbone, factors = split_preference_projector(saved)
    assert backbone and all("preference_projector" not in key for key in backbone)
    native = SimpleNamespace(
        _dit_modules=["transformer"], transformer=SimpleNamespace(time_embedder=torch.nn.Identity())
    )
    for weights in (left, right):
        request = SimpleNamespace(sampling_params=SimpleNamespace(extra_args={"preference_weights": weights.tolist()}))
        with engine.use_adapter("reference"):
            torch.testing.assert_close(projector(embedding, weights), embedding)
        with engine.use_adapter("old"), native_preference_condition(native, request, factors):
            expected = projector(embedding, weights)
            torch.testing.assert_close(native.transformer.time_embedder(embedding), expected)
        assert not torch.allclose(expected, projector(embedding, weights))
        torch.testing.assert_close(native.transformer.time_embedder(embedding), embedding)
    with pytest.raises(ValueError, match="both preference projector factors"):
        split_preference_projector(backbone)


def test_synced_rollout_returns_the_preference_used_for_denoising(monkeypatch):
    pipeline = MiniMaxH3ParetoNFTPipeline.__new__(MiniMaxH3ParetoNFTPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._dit_modules = ["transformer"]
    pipeline.transformer = SimpleNamespace(arch=SimpleNamespace(ffn_hidden_size=16), time_embedder=torch.nn.Identity())
    weights = [0.7, 0.2, 0.1]
    factors = {
        "transformer.time_embedder.preference_projector.lora_A.weight": torch.ones(2, 6),
        "transformer.time_embedder.preference_projector.lora_B.weight": torch.ones(8, 2),
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.ones(2, 8),
    }
    mapped, _ = pipeline.map_lora_update_to_engine(factors, {"target_modules": ["to_q"]})
    assert set(mapped) == {"transformer.blocks.0.attn.to_q.lora_A.weight"}

    def denoise(self, _request):
        output = self.transformer.time_embedder(torch.zeros(2, 8))
        return DiffusionOutput(output={"metadata": {"rl": {"latents_clean": output}}})

    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, "forward", denoise)
    request = SimpleNamespace(sampling_params=SimpleNamespace(extra_args={"preference_weights": weights}))
    rl = pipeline.forward(request).output["metadata"]["rl"]
    assert rl["latents_clean"].abs().min() > 0
    torch.testing.assert_close(rl["preference_weights"], torch.tensor([weights]))


@pytest.mark.parametrize("sp_size", [1, 2])
def test_tiny_h3_gradients_and_preference_replay(sp_size):
    torch.manual_seed(19)
    model = _actor()
    model.enable_gradient_checkpointing()
    inputs = _layout_inputs()
    model_inputs = {"preference_weights": torch.eye(3), "_h3_sp_size": sp_size}
    initial = MiniMaxH3ParetoNFT._forward_sample(model, inputs, model_inputs, 0)[0]
    initial.square().mean().backward()
    projector = model.time_embedder.preference_projector
    assert projector.lora_B["default"].weight.grad.abs().max() > 0
    with torch.no_grad():
        projector.lora_B["default"].weight.normal_()
        left = MiniMaxH3ParetoNFT._forward_sample(model, inputs, model_inputs, 0)[0]
        right = MiniMaxH3ParetoNFT._forward_sample(model, inputs, model_inputs, 1)[0]
        assert not torch.allclose(left, right)
        model.set_adapter("reference")
        frozen = MiniMaxH3ParetoNFT._forward_sample(model, inputs, model_inputs, 1)[0]
        torch.testing.assert_close(initial, frozen)
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3Pipeline", "pareto_nft") is MiniMaxH3ParetoNFT
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "pareto_nft") is MiniMaxH3ParetoNFTPipeline
