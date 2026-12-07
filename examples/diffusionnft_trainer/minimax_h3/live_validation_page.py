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
"""Publish live validation scores and video links alongside the training log."""

import json
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

from .summarize_offline_validation import _read_scored_row

METRICS = ("score", "instruction_following", "source_fidelity", "visual_quality")
TRAIN_KEYS = ("critic/rewards/mean", *(f"critic/reward/video_edit/{k}/mean" for k in METRICS[1:]))


def _training_points(path: Path) -> list[dict]:
    points = {}
    if path.is_file():
        with path.open(errors="replace") as log:
            for line in log:
                if "critic/rewards/mean:" not in line:
                    continue
                fields = dict(re.findall(r"([\w/]+):([-+\d.eE]+)(?=\s|$)", line))
                if "training/global_step" in fields and all(k in fields for k in TRAIN_KEYS):
                    step = int(fields["training/global_step"])
                    values = [float(fields[k]) for k in TRAIN_KEYS]
                    if all(map(math.isfinite, values)):
                        points[step] = {"step": step, **dict(zip(METRICS, values, strict=True))}
    return [points[k] for k in sorted(points)]


def _publish(path: Path, content: str) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


class LiveValidationPage:
    """Read atomically published worker reports and expose matched pairs to the browser."""

    def __init__(self, run: Path, sweep: Path, checkpoints: list[Path], baseline: Path):
        self.run = run
        self.sweep = sweep
        self.snapshot = sweep / "validation_live.js"
        self.steps = [int(p.name.removeprefix("global_step_")) for p in checkpoints]
        self.results = {step: {} for step in self.steps}
        self.baseline = {}
        self.identities = {}
        self.last_poll = 0.0
        self.last_state = None
        self.log_stamp = -1
        self.history = []
        # Expose the baseline's archived sources and videos under the new run's HTTP root.
        media_root = sweep / "baseline_validation"
        if media_root.is_symlink():
            if media_root.resolve() != baseline.parent.resolve():
                raise ValueError(f"Existing baseline link {media_root} points to {media_root.resolve()}")
        else:
            media_root.symlink_to(baseline.parent, target_is_directory=True)
        summary = json.loads((baseline / "summary.json").read_text())
        for sample in summary["samples"]:
            report = baseline / sample["report"]
            r = json.loads(report.read_text())
            i = r["row_index"]
            if i != sample["row_index"] or i in self.baseline or r["step"] != 0:
                raise ValueError(f"Invalid baseline sample in {report}")
            self.identities[i] = self._identity(r)
            source = (report.parent / r["source_preview"]).resolve().relative_to(baseline.parent)
            video = (report.parent / r["generated_video"]).resolve().relative_to(baseline.parent)
            self.baseline[i] = {
                "i": i,
                "instruction": r["edit_instruction"],
                "source": self._url(media_root / source),
                "sft": self._url(media_root / video),
                "a": [r[k] for k in METRICS],
            }
        for step in self.steps:
            self._read_step(step)
        status = "已载入已有评测结果，准备续跑。" if any(self.results.values()) else "已载入 V6 基线，等待第一个 checkpoint。"
        self.refresh(None, status, force=True)
        template = Path(__file__).with_name("validation_dashboard.html").read_text()
        _publish(run / "validation.html", template.replace("__SNAPSHOT_PATH__", self._url(self.snapshot)))

    def _url(self, path: Path) -> str:
        return quote(os.path.relpath(path, self.run), safe="/")

    @staticmethod
    def _identity(row: dict) -> tuple:
        return tuple(row[k] for k in ("sample_id", "seed", "source_video", "prompt", "rollout_shape"))

    def _read_step(self, step: int) -> None:
        results = self.results[step]
        if len(results) == len(self.baseline):
            return
        for path in (self.sweep / f"global_step_{step}").glob("group_*/row_*.json"):
            i = int(path.stem.removeprefix("row_"))
            if i in results:
                continue
            row = _read_scored_row(path, i, step)
            if row is None:
                continue
            if self._identity(row) != self.identities.get(i):
                raise ValueError(f"Validation sample differs from the V6 baseline: {path}")
            results[i] = {
                "i": i, "rl": self._url(path.parent / row["generated_video"]), "b": [row[k] for k in METRICS],
            }

    def refresh(self, step: int | None, status: str, *, force: bool = False, finished: bool = False) -> None:
        """Publish new pairs at most every ten seconds during inference."""
        now = time.monotonic()
        if not force and now - self.last_poll < 10:
            return
        self.last_poll = now
        if step is not None:
            self._read_step(step)
        log = self.run / "train.log"
        stamp = log.stat().st_mtime_ns if log.is_file() else 0
        if stamp != self.log_stamp:
            self.history = _training_points(log)
            self.log_stamp = stamp
        state = (step, status, finished, stamp, sum(map(len, self.results.values())))
        if state == self.last_state:
            return
        payload = {
            "version": str(time.time_ns()), "current": step, "status": status, "finished": finished,
            "steps": self.steps, "total": len(self.baseline), "baseline": self.baseline, "history": self.history,
            "results": {k: list(v.values()) for k, v in self.results.items()},
        }
        _publish(self.snapshot, "window.receiveValidation(" + json.dumps(payload, allow_nan=False) + ");\n")
        self.last_state = state
