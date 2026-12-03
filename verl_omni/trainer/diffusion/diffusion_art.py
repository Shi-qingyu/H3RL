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
"""DiffusionART covariance guidance and velocity regression, adapted from https://github.com/vanzll/DiffusionART."""

from collections import Counter
from collections.abc import Hashable, Sequence

import torch


@torch.no_grad()
def art_group_guidance(endpoints: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Compute one frozen float32 direction over the valid features of a complete [K, ...] prompt group."""
    if endpoints.ndim < 2 or endpoints.numel() == 0 or len(endpoints) < 2 or rewards.shape != (len(endpoints),):
        raise ValueError("DiffusionART needs at least two endpoints and one scalar reward per endpoint")
    endpoints = endpoints.float()
    rewards = rewards.to(endpoints)
    if not torch.isfinite(rewards).all() or not torch.isfinite(endpoints).all():
        raise ValueError("DiffusionART endpoint latents and rewards must be finite")

    # Subtract common offsets first so constant rewards/endpoints give exactly zero guidance.
    rewards = rewards - rewards[0]
    centered_rewards = rewards - rewards.mean()
    centered_endpoints = endpoints - endpoints[0]
    covariance = torch.tensordot(centered_rewards, centered_endpoints, dims=1) / (len(endpoints) - 1)
    reward_mad = centered_rewards.abs().mean()
    direction = covariance / torch.where(reward_mad > 0, reward_mad, 1.0)
    return direction / direction.square().mean().sqrt().clamp_min(1e-5)


def art_window_indices(uids: Sequence[Hashable], group_size: int) -> list[int]:
    """Order rollout rows into two equally sized windows, preserving row order within each window."""
    if group_size < 2 or group_size % 2:
        raise ValueError("DiffusionART requires an even rollout group size of at least two")
    sizes = Counter(uids)
    if not sizes or any(size != group_size for size in sizes.values()):
        raise ValueError("DiffusionART requires complete prompt groups before splitting update windows")
    counts = Counter()
    windows = ([], [])
    for index, uid in enumerate(uids):
        window = int(counts[uid] >= group_size // 2)
        windows[window].append(index)
        counts[uid] += 1
    return windows[0] + windows[1]


def art_velocity_loss(
    current: torch.Tensor,
    old: torch.Tensor,
    guidance: torch.Tensor,
    sigma: torch.Tensor,
    next_sigma: torch.Tensor,
    *,
    guidance_gain: float = 1.0,
    reference_noise_level: float = 0.8,
    kl_threshold: float = 1e-5,
) -> torch.Tensor:
    """Return [B] sigma-weighted losses on ODE states using the scheduler-reference directional mask.

    The [B, ...] predictions use dz/dsigma. Positive endpoint guidance therefore shifts
    the target toward smaller velocity. Both [B] sigma vectors refer to the same modality.
    """
    if current.ndim < 2 or old.shape != current.shape or guidance.shape != current.shape:
        raise ValueError("DiffusionART expects current, old and guidance tensors with matching [B, ...] shapes")
    if sigma.shape != (len(current),) or next_sigma.shape != sigma.shape:
        raise ValueError("DiffusionART expects one current and next sigma per sample")
    current = current.float()
    sigma = sigma.detach().to(current)
    next_sigma = next_sigma.detach().to(current)
    drift = current - old.detach().to(current)
    guidance = guidance.detach().to(current)
    features = tuple(range(1, current.ndim))
    rms = guidance.square().mean(features, keepdim=True).sqrt()
    residual = -guidance_gain * (guidance / rms.clamp_min(1e-5)) - drift
    with torch.no_grad():
        # The reference SDE uses fixed noise at sigma=1 and a sigma-dependent variance at later steps.
        dt = next_sigma - sigma
        initial = torch.isclose(sigma, torch.ones_like(sigma), atol=1e-5, rtol=0)
        noise_sq = reference_noise_level**2
        variance = torch.where(initial, noise_sq, noise_sq * sigma / (1 - sigma).clamp_min(1e-5) * (-dt))
        coefficient = torch.where(initial, dt, dt * (1 + 0.5 * noise_sq))
        movement = coefficient.square() * drift.square().mean(features) / (2 * variance.clamp_min(1e-10))
        outward = (drift * residual).mean(features) > 0
        active = (rms.reshape(-1) > 0) & (sigma > 0) & (guidance_gain > 0)
        keep = active & ~((movement >= kl_threshold) & outward)
    return torch.where(keep, sigma * residual.square().mean(features), 0.0)
