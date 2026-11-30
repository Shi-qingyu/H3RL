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
"""Exercise H3 short-reference filtering and sampler checkpoint compatibility."""

from itertools import islice
from types import SimpleNamespace

import pytest

from examples.diffusionnft_trainer.minimax_h3.video_edit_shape_sampler import VideoEditShapeSampler


def _make_sampler(rows):
    return VideoEditShapeSampler(SimpleNamespace(dataframe={"extra_info": rows}), {"gen_batch_size": 4, "seed": 42})


def _row(valid_frames, width=480):
    return {"rollout_shape": {"num_frames": 39, "height": 864, "width": width}, "source_valid_frames": valid_frames}


def test_skip_short_references_and_resume_old_cursor():
    rows = [_row(n) for n in (19, 22, 21, 35)] + [_row(18, 512), _row(40, 544)]
    original = list(_make_sampler([{**row, "source_valid_frames": 39} for row in rows]))
    sampler = _make_sampler(rows)
    length = len(sampler)
    order = list(sampler)
    assert set(order) == {1, 3, 5}
    assert length == len(order) == 8
    for start in range(0, length, 4):
        assert len({rows[i]["rollout_shape"]["width"] for i in order[start : start + 4]}) == 1

    for position in range(len(original) + 1):
        sampler.load_state_dict({"epoch": 0, "position": position})
        eligible_slots = sum(i != 4 for i in original[:position])
        assert list(sampler) == order[eligible_slots:]

    stream = iter(sampler)
    prefix = list(islice(stream, 3))
    resumed = _make_sampler(rows)
    resumed.load_state_dict(sampler.state_dict())
    assert list(resumed) == list(stream)
    assert len(prefix) == 3


def test_legacy_frame_counts_and_probe_errors(monkeypatch):
    import subprocess

    short = {**_row(None), "num_frames": 39, "source_padding_frames": 18}
    unknown = {**_row(None), "source_video": "old.mp4"}

    def decode(args, *, check, stdout):
        assert check and stdout == subprocess.PIPE and "old.mp4" in args
        return SimpleNamespace(stdout=bytes(22))

    monkeypatch.setattr(subprocess, "run", decode)
    assert set(_make_sampler([short, unknown])) == {1}
    with pytest.raises(ValueError, match="enough reference frames"):
        _make_sampler([short])

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        _make_sampler([unknown])
