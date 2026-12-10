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
"""H3 video-edit preferences in instruction following, source fidelity and visual quality order.

The boundary sampling follows https://github.com/Shelley-Golan/ParetoSlider.
"""

import hashlib

import numpy as np


def validate_preference_weights(weights) -> list[float]:
    """Return three finite, nonnegative weights on the simplex as a JSON-compatible list."""
    values = np.asarray(weights)
    if values.shape != (3,) or values.dtype.kind not in "fiu":
        raise ValueError("preference_weights must be three numeric weights in IF, SF, VQ order.")
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0, rtol=0, atol=1e-6):
        raise ValueError("preference_weights must be finite, nonnegative and sum to one.")
    return values.tolist()


def sample_preference_weights(group: str, step: int, seed: int) -> list[float]:
    """Draw one reproducible three-objective ParetoSlider preference per source/instruction group and step."""
    digest = hashlib.blake2b(f"{seed}:{step}:{group}".encode(), digest_size=16).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    # Three-objective sampler from Shelley-Golan/ParetoSlider: vertices 50%, edges 35%, interior 15%.
    draw = rng.random()
    if draw < 0.5:
        weights = np.zeros(3)
        weights[rng.integers(3)] = 1.0
    elif draw < 0.85:
        weights = np.zeros(3)
        weights[rng.choice(3, size=2, replace=False)] = rng.dirichlet([1.0, 1.0])
    else:
        weights = rng.dirichlet([1.0, 1.0, 1.0])
    return weights.tolist()
