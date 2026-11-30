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
"""Group V6 native video shapes into complete RL prompt batches."""

import logging
import random
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from itertools import cycle
from typing import Any

from torch.utils.data import Sampler

# The H3 reference VAE needs one complete 22-frame chunk at 24 FPS.
_MIN_REFERENCE_FRAMES = 22


def _has_enough_reference_frames(info: dict) -> bool:
    frames = info.get("source_valid_frames")
    if frames is None and info.get("source_padding_frames") is not None:
        frames = info["num_frames"] - info["source_padding_frames"]
    if frames is not None:
        return frames >= _MIN_REFERENCE_FRAMES

    # Older receipts can omit the unpadded length. Count only the first chunk
    # after the same FPS conversion as the reference encoder, one byte per frame.
    probe = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            info["source_video"],
            "-map",
            "0:v:0",
            "-vf",
            "fps=24,scale=1:1",
            "-frames:v",
            str(_MIN_REFERENCE_FRAMES),
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    return len(probe.stdout) >= _MIN_REFERENCE_FRAMES


class VideoEditShapeSampler(Sampler[int]):
    """Shuffle homogeneous batches of encodable reference videos.

    Rollout repeats each prompt ``n`` times after sampling. A global prompt batch
    must therefore have one frame count and canvas before it is split across
    rollout workers and actor data-parallel ranks.
    """

    def __init__(self, data_source: Any, data_config: Any) -> None:
        self.batch_size = int(data_config.get("gen_batch_size") or data_config.train_batch_size)
        if self.batch_size <= 0:
            raise ValueError("VideoEditShapeSampler requires a positive prompt batch size.")
        self.seed = int(data_config.get("seed") or 0)
        self.buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        self.short_references: set[int] = set()
        for index, info in enumerate(data_source.dataframe["extra_info"]):
            shape = info.get("rollout_shape")
            if not isinstance(shape, dict):
                raise ValueError("Prepare V6 data with per-sample rollout_shape before using this sampler.")
            key = tuple(shape[name] for name in ("num_frames", "height", "width"))
            if any(type(value) is not int or value <= 0 for value in key):
                raise ValueError(f"Invalid rollout shape at dataset row {index}: {key}.")
            self.buckets[key].append(index)
            if not _has_enough_reference_frames(info):
                self.short_references.add(index)
        self.epoch_size = 0
        self.cursor_limit = 0
        for indices in self.buckets.values():
            slots = len(indices) + (-len(indices)) % self.batch_size
            self.cursor_limit += slots
            if any(index not in self.short_references for index in indices):
                self.epoch_size += slots
        if self.short_references:
            logging.getLogger(__name__).warning(
                "Skipping %d H3 training rows with fewer than %d reference frames.",
                len(self.short_references),
                _MIN_REFERENCE_FRAMES,
            )
            if self.epoch_size == 0:
                raise ValueError("No H3 training rows have enough reference frames.")
        self.epoch = 0
        self.position = 0

    def __len__(self) -> int:
        return self.epoch_size

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for key in sorted(self.buckets):
            indices = list(self.buckets[key])
            rng.shuffle(indices)
            remainder = (-len(indices)) % self.batch_size
            if remainder:
                indices.extend(rng.choices(indices, k=remainder))
            # Preserve the original shuffle and cursor for saved dataloaders.
            # Fill short slots from the same shape; an empty bucket yields no rows.
            replacements = cycle([i for i in indices if i not in self.short_references])
            slots = [i if i not in self.short_references else next(replacements, None) for i in indices]
            batches.extend(slots[start : start + self.batch_size] for start in range(0, len(slots), self.batch_size))
        rng.shuffle(batches)
        order = [index for batch in batches for index in batch]
        while self.position < len(order):
            index = order[self.position]
            self.position += 1
            if index is not None:
                yield index
        self.position = 0
        self.epoch += 1

    def state_dict(self) -> dict[str, int]:
        """Save the current shuffled epoch and cursor for StatefulDataLoader."""
        return {"epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        """Restore the same batch order and next sample on checkpoint resume."""
        self.epoch = int(state_dict["epoch"])
        self.position = int(state_dict["position"])
        if self.epoch < 0 or not 0 <= self.position <= self.cursor_limit:
            raise ValueError("Invalid VideoEditShapeSampler checkpoint state.")
