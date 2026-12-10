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
"""CPU tests for MiniMax H3 token-id-native prompt preparation."""

import asyncio
from types import SimpleNamespace

import pytest

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
from verl_omni.pipelines.minimax_h3_diffusion_nft.agent_loop import (
    MiniMaxH3DiffusionSingleTurnAgentLoop,
    MiniMaxH3ParetoNFTAgentLoop,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    MINIMAX_H3_TOKEN_ID_NATIVE_KEY,
    messages_to_text,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.preference import sample_preference_weights
from verl_omni.pipelines.rollout_request import OmniRolloutRequest
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy


def test_messages_to_text_ignores_structured_media_items():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": object()},
                {"type": "video", "video": object()},
                {"type": "text", "text": "A campfire under the stars."},
            ],
        }
    ]

    assert messages_to_text(messages) == "A campfire under the stars."


def test_h3_agent_loop_preserves_reference_media_paths():
    agent = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)
    image = object()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "video", "video": "/tmp/reference.mp4", "start_time_seconds": 1.5},
                {"type": "audio", "audio": "/tmp/reference.wav"},
                {"type": "text", "text": "Animate the references."},
            ],
        }
    ]

    media = asyncio.run(agent.process_multi_modal_info(messages))

    assert media == {
        "images": [image],
        "videos": [{"path": "/tmp/reference.mp4", "start_time_seconds": 1.5}],
        "audios": ["/tmp/reference.wav"],
    }


def test_h3_agent_loop_marks_token_ids_as_native(monkeypatch):
    async def capture_sampling_params(self, sampling_params, **kwargs):
        del self, kwargs
        return sampling_params

    monkeypatch.setattr(DiffusionSingleTurnAgentLoop, "run", capture_sampling_params)
    agent = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)

    result = asyncio.run(agent.run({"temperature": 1.0}, raw_prompt=[]))

    assert result == {"temperature": 1.0, MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True}


@pytest.fixture
def pareto_request(monkeypatch):
    async def capture(self, sampling_params, **kwargs):
        return sampling_params

    monkeypatch.setattr(DiffusionSingleTurnAgentLoop, "run", capture)
    agent = object.__new__(MiniMaxH3ParetoNFTAgentLoop)
    agent.rollout_config = SimpleNamespace(seed=42)
    return lambda params, **kwargs: asyncio.run(agent.run(params, **kwargs))


def test_pareto_repeats_and_restarts_share_preference(pareto_request):
    info = {"sample_id": "video-1-edit-2"}
    # Per-rollout noise seeds and ephemeral trainer uids can both change.
    params = {"global_steps": 6, "seed": 1, "extra_args": {"output_type": "latent"}}
    first = pareto_request(params, uid="a", extra_info=info)
    repeated = pareto_request({**params, "seed": 2}, uid="a", extra_info=info)
    replayed = pareto_request(params, uid="b", extra_info=info)
    assert first["extra_args"] == repeated["extra_args"] == replayed["extra_args"]
    assert first["extra_args"]["output_type"] == "latent"
    assert "preference_weights" not in params["extra_args"]
    assert first[MINIMAX_H3_TOKEN_ID_NATIVE_KEY] is True
    assert first["extra_args"]["preference_weights"] == sample_preference_weights(info["sample_id"], 6, 42)
    next_step = pareto_request({**params, "global_steps": 7}, uid="b", extra_info=info)
    assert next_step["extra_args"]["preference_weights"] != first["extra_args"]["preference_weights"]

    engine = SimpleNamespace(
        default_sampling_params_list=[None],
        engine=SimpleNamespace(get_stage_metadata=lambda index: SimpleNamespace(stage_type="diffusion")),
    )
    request = OmniRolloutRequest.from_generate_kwargs(prompt_ids=[1])
    _, engine_params = DiffusionStrategy(SimpleNamespace(engine=engine)).preprocess_input(request, first, None)
    assert engine_params[-1].extra_args["preference_weights"] == first["extra_args"]["preference_weights"]


def test_pareto_sampling_covers_simplex_boundaries():
    counts = [0, 0, 0]
    samples = 2000
    for step in range(samples):
        weights = sample_preference_weights("source-with-instruction", step, 42)
        assert len(weights) == 3 and min(weights) >= 0
        assert sum(weights) == pytest.approx(1.0)
        counts[sum(weight > 0 for weight in weights) - 1] += 1
    assert [count / samples for count in counts] == pytest.approx([0.5, 0.35, 0.15], abs=0.04)


def test_pareto_fixed_preferences_and_group_uid_fallback(pareto_request):
    weights = [0.2, 0.3, 0.5]
    for params, info in [
        ({}, {"preference_weights": weights}),
        ({"preference_weights": weights}, {}),
        ({"preference_weights": weights}, {"preference_weights": None}),
        ({"extra_args": {"preference_weights": weights}}, {}),
    ]:
        assert pareto_request(params, extra_info=info)["extra_args"]["preference_weights"] == weights
    assert pareto_request({"global_steps": 7}, uid="group")["extra_args"]["preference_weights"] == (
        sample_preference_weights("group", 7, 42)
    )


@pytest.mark.parametrize("weights", [[1, 0], [0.7, 0.2, 0.2], [-0.1, 0.1, 1.0], [float("nan"), 0, 1]])
def test_pareto_invalid_fixed_preference_is_rejected(pareto_request, weights):
    with pytest.raises(ValueError, match="preference_weights"):
        pareto_request({"preference_weights": weights})


def test_h3_agent_loop_inherits_base_initialization_without_tokenization():
    """The inherited base initializer supplies CT state without tokenization."""

    class ExplodingTokenizer:
        def __call__(self, *args, **kwargs):
            raise AssertionError("H3 initialization must not tokenize")

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("H3 initialization must not apply a chat template")

    rollout = SimpleNamespace(prompt_length=64)
    trainer_config = SimpleNamespace(config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout)))
    tokenizer = ExplodingTokenizer()

    agent = MiniMaxH3DiffusionSingleTurnAgentLoop(
        trainer_config,
        server_manager=object(),
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=None,
        data_config=SimpleNamespace(config={}),
    )

    assert agent.tokenizer is tokenizer
    assert agent.rollout_config is rollout
    assert agent.extra_tokenizer_map == {}
    assert agent.continuous_token_builder is not None


@pytest.mark.parametrize("method_name", ["ct_build_initial_tokens", "apply_chat_template"])
def test_h3_agent_loop_tokenizes_raw_text_without_special_tokens(method_name):
    calls = []

    class Tokenizer:
        def __call__(self, text, **kwargs):
            calls.append((text, kwargs))
            return {"input_ids": [11, 12, 13]}

    async def run():
        agent = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)
        agent.tokenizer = Tokenizer()
        agent.rollout_config = SimpleNamespace(prompt_length=128)
        agent.loop = asyncio.get_running_loop()
        return await getattr(agent, method_name)(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": object()},
                        {"type": "text", "text": "Raw H3 prompt"},
                    ],
                }
            ],
            images=[object()],
        )

    assert asyncio.run(run()) == [11, 12, 13]
    assert calls == [
        (
            "Raw H3 prompt",
            {
                "padding": False,
                "truncation": True,
                "max_length": 128,
                "add_special_tokens": False,
            },
        )
    ]


@pytest.mark.parametrize("method_name", ["ct_build_initial_tokens", "apply_chat_template"])
def test_h3_agent_loop_rejects_empty_text(method_name):
    async def run():
        agent = object.__new__(MiniMaxH3DiffusionSingleTurnAgentLoop)
        agent.rollout_config = SimpleNamespace(prompt_length=128)
        return await getattr(agent, method_name)([{"role": "user", "content": [{"type": "image"}]}])

    with pytest.raises(ValueError, match="non-empty text prompt"):
        asyncio.run(run())
