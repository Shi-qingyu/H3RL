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
"""Numerical contracts for DiffusionART's covariance direction, replay windows and corrective mask."""

import pytest
import torch

from verl_omni.trainer.diffusion.diffusion_art import art_group_guidance, art_velocity_loss, art_window_indices


def test_complete_group_covariance_is_frozen_and_points_cleanward():
    endpoints = torch.tensor([[3.0, 4], [5, 8], [0, 3], [0, 3]], requires_grad=True)
    rewards = torch.tensor([2.0, 6, 1, 1], requires_grad=True)
    direction = art_group_guidance(endpoints, rewards)
    covariance = ((rewards.detach() - rewards.mean().detach())[:, None] * endpoints.detach()).sum(0) / 3
    torch.testing.assert_close(direction, covariance / covariance.square().mean().sqrt())
    assert not direction.requires_grad
    torch.testing.assert_close(art_group_guidance(endpoints, -rewards), -direction)

    tied_rewards = torch.full_like(rewards, 0.11)
    torch.testing.assert_close(art_group_guidance(endpoints, tied_rewards), torch.zeros_like(direction))
    constant_endpoints = endpoints[:1].expand_as(endpoints)
    torch.testing.assert_close(art_group_guidance(constant_endpoints, rewards), torch.zeros_like(direction))


def test_disjoint_windows_preserve_order_and_every_prompt():
    uids = ["p", "q", "q", "q", "p", "p", "q", "p"]
    assert art_window_indices(uids, 4) == [0, 1, 2, 4, 3, 5, 6, 7]
    with pytest.raises(ValueError, match="complete"):
        art_window_indices(uids[:-1], 4)
    with pytest.raises(ValueError, match="even"):
        art_window_indices(uids, 3)


def test_first_update_uses_sigma_weighted_frozen_target():
    current = torch.tensor([[1.0, 2], [2, 3]], requires_grad=True)
    old = current.detach().clone().requires_grad_(True)
    direction = torch.tensor([[0.0, 5], [0, 0]], requires_grad=True)
    sigma = torch.tensor([0.5, 1.0])
    losses = art_velocity_loss(current, old, direction, sigma, sigma - 0.1, guidance_gain=2.0)
    torch.testing.assert_close(losses, torch.tensor([2.0, 0.0]))
    losses.sum().backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0.0, 2**0.5], [0, 0]]))
    assert old.grad is None
    assert direction.grad is None


def test_second_update_masks_outward_motion_and_allows_restoration():
    # At the same drift and dt, the first and second rows lie on opposite sides of the reference threshold.
    current = torch.tensor([[-0.05], [-0.05], [-2.0]], requires_grad=True)
    sigma = torch.tensor([1.0, 0.5, 0.5])
    losses = art_velocity_loss(
        current, torch.zeros_like(current), torch.ones_like(current), sigma, sigma - 0.1, kl_threshold=6e-5
    )
    torch.testing.assert_close(losses, torch.tensor([0.95**2, 0.0, 0.5]))
    losses.sum().backward()
    torch.testing.assert_close(current.grad, torch.tensor([[1.9], [0.0], [-1.0]]))
