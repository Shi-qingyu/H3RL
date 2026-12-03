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
"""Check that DiffusionART trains against the same full-group target over two separately dispatched updates."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from ray import cloudpickle
from verl import DataProto
from verl.protocol import BatchData
from verl.utils import tensordict_utils as tu

from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
    _to_diffusion_worker_tensordict,
    update_diffusion_actor_metrics,
)
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.utils.losses import diffusion_loss
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding


def _actor_batch(*, ties=False):
    uids = np.array(["p", "q", "q", "q", "p", "p", "q", "p"], dtype=object)
    rows = torch.arange(len(uids))
    scores = rows.float()
    endpoints = scores[:, None] * torch.tensor([[1.0, -1.0, 1.0]])
    sigmas = torch.tensor([[1.0, 1.0], [0.75, 0.5], [0.375, 0.25]]).expand(len(uids), -1, -1)
    batch = DataProto.from_dict(
        tensors={
            "all_latents": torch.stack((-endpoints, -endpoints, -endpoints, endpoints), dim=1),
            "all_timesteps": 1000 * sigmas[:, :, 0],
            "art_sigmas": sigmas,
            "art_feature_sizes": torch.tensor([2, 1]).expand(len(uids), -1),
            "art_old_velocity": torch.zeros(len(uids), 3, 3),
            "row_index": rows,
        },
        non_tensors={"uid": uids},
    )
    cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=4)))
    rewards = torch.zeros_like(scores) if ties else scores
    return get_diffusion_loss_fn("diffusion_art").prepare_actor_batch(batch, rewards[:, None], cfg)


@pytest.mark.parametrize("staging", [True, False])
def test_disjoint_updates_replay_one_forward_per_state(monkeypatch, staging):
    batch = _actor_batch()
    directions = torch.tensor([1.0, -1.0, 1.0]).expand(8, -1)
    torch.testing.assert_close(batch.batch["art_guidance"], directions)
    torch.testing.assert_close(batch.batch["train_timesteps"], torch.tensor([1000.0, 750]).expand(8, -1))
    torch.testing.assert_close(batch.batch["art_next_sigmas"][0], torch.tensor([[0.75, 0.5], [0.375, 0.25]]))
    assert batch.batch["all_latents"].shape == batch.batch["art_old_velocity"].shape == (8, 2, 3)
    rows = batch.batch["row_index"]
    for key, lengths, width in (
        ("prompt_embeds", rows % 3 + 1, 4),
        ("condition_video_rows", (rows + 1) % 4 + 1, 3),
        ("condition_audio_rows", (rows + 2) % 2 + 1, 2),
    ):
        values = torch.arange(len(rows) * 5 * width, dtype=torch.float32).view(len(rows), 5, width)
        mask = torch.arange(5) < lengths[:, None]
        batch.batch[key] = values.masked_fill(~mask[:, :, None], -1)
        batch.batch[key + "_mask"] = mask
        if key.endswith("_rows"):
            batch.batch[key.removesuffix("rows") + "row_count"] = lengths[:, None]

    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([parameter], lr=1e-4)
    actor = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=4, diffusion_loss=DiffusionLossConfig(loss_mode="diffusion_art")
    )
    engine = object.__new__(diffusers_impl.ARTDiffusersFSDPEngine)
    engine.module = parameter
    engine.model_config = SimpleNamespace(
        architecture="MiniMaxH3Pipeline", algorithm="diffusion_art", external_lib=None
    )
    engine.ulysses_sequence_parallel_size = 1
    engine.use_ulysses_sp = False
    engine.scheduler = None
    engine.get_data_parallel_group = lambda: None
    engine.postprocess_batch_func = lambda *, output_lst, **kwargs: output_lst[0]["loss"]
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: "cpu")

    def prepare_inputs(*, latents, micro_batch, prompt_embeds, prompt_embeds_mask, **kwargs):
        for key in ("prompt_embeds", "condition_video_rows", "condition_audio_rows"):
            values = prompt_embeds if key == "prompt_embeds" else micro_batch[key]
            mask = prompt_embeds_mask if key == "prompt_embeds" else micro_batch[key + "_mask"]
            for idx, row in enumerate(micro_batch["row_index"].tolist()):
                expected = batch.batch[key][row, batch.batch[key + "_mask"][row]]
                torch.testing.assert_close(values[idx, mask[idx]], expected)
        return {"state": latents}, None

    monkeypatch.setattr(diffusers_impl, "prepare_model_inputs", prepare_inputs)

    # A constant audio head distinguishes equal stream weights from a mean over packed features.
    def predict(*, module, model_inputs, **kwargs):
        state = model_inputs["state"]
        return module * torch.tensor([1.0, -1, 0]).expand_as(state) + state * 0.0

    forward = MagicMock(side_effect=predict)
    monkeypatch.setattr(diffusers_impl, "forward", forward)
    rank_rows = []
    after_update = []

    def update_actor(window):
        assert tu.get_non_tensor_data(window, "mini_batch_size", None) == len(window)
        assert tu.get_non_tensor_data(window, "global_batch_size", None) == len(window)
        # Ray serializes the locked consolidated shards and workers receive mutable TensorDicts.
        shards = [cloudpickle.loads(cloudpickle.dumps(shard)) for shard in BatchData(window).chunk(chunks=2)]
        rank_rows.append([shard["row_index"].tolist() for shard in shards])
        optimizer.zero_grad()
        for shard in shards:
            tu.assign_non_tensor(shard, enable_timestep_staging=staging, micro_batch_size_per_gpu=len(shard))
            for minibatch in tu.make_iterator(shard, mini_batch_size=len(shard), epochs=1):
                losses = engine.forward_backward_batch(minibatch, partial(diffusion_loss, actor))
        parameter.grad.div_(len(shards))  # FSDP averages rank gradients.
        optimizer.step()
        after_update.append(parameter.item())
        return tu.get_tensordict({}, non_tensor_dict={"metrics": {"loss": losses}})

    worker_batch = embeds_padding_2_no_padding(_to_diffusion_worker_tensordict(batch))
    assert worker_batch["prompt_embeds"].is_nested and worker_batch["condition_video_rows"].is_nested
    metrics = update_diffusion_actor_metrics(SimpleNamespace(update_actor=update_actor), worker_batch)
    assert metrics["optimizer_steps_per_rollout"] == 2
    assert rank_rows == [[[0, 1], [2, 4]], [[3, 5], [6, 7]]]
    assert forward.call_count == 8
    # Equal stream weights give a video gradient of (1 + .75) / 2 on the first update.
    assert after_update[0] == pytest.approx(-0.875e-4)
    assert after_update[1] < after_update[0]
    torch.testing.assert_close(batch.batch["art_old_velocity"], torch.zeros(8, 2, 3))


def test_tied_rewards_skip_optimizer_and_weight_decay():
    batch = _actor_batch(ties=True)
    torch.testing.assert_close(batch.batch["art_guidance"], torch.zeros(8, 3))
    worker = MagicMock()
    metrics = update_diffusion_actor_metrics(worker, batch.to_tensordict())
    worker.update_actor.assert_not_called()
    assert metrics["optimizer_steps_per_rollout"] == 0
