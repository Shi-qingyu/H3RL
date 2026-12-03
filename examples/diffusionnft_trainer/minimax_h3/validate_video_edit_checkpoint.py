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
"""Evaluate one H3 checkpoint or compare a training run's saved policies on fixed validation rows."""

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import numpy as np
import pyarrow.parquet as pq

PACKAGE = "examples.diffusionnft_trainer.minimax_h3"
METRICS = ("score", "instruction_following", "source_fidelity", "visual_quality")


def _gpu_pairs(gpus: str) -> list[str]:
    ids = [item.strip() for item in gpus.split(",")]
    if (
        len(ids) not in (4, 6)
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch(r"0|[1-9][0-9]*|GPU-[0-9a-fA-F-]+", i) for i in ids)
    ):
        raise argparse.ArgumentTypeError("Pass four or six distinct GPU IDs in TP pairs.")
    return [",".join(ids[i : i + 2]) for i in range(0, len(ids), 2)]


def _validation_groups(data_file: Path, count: int, num_groups: int = 3) -> tuple[list[int], list[list[int]]]:
    info = pq.read_table(data_file, columns=["extra_info"])["extra_info"]
    if not len(info) or count < 0:
        raise ValueError("The validation split must be nonempty and --num-samples must be >= 0.")
    # Match the V6 trainer's data.seed=42 selection; 0 requests the full split.
    indices = list(range(len(info)))
    if 0 < count < len(info):
        indices = np.random.default_rng(42).choice(len(info), count, replace=False).tolist()
    costs = {}
    for index in indices:
        shape = info[index].as_py()["rollout_shape"]
        costs[index] = shape["num_frames"] * shape["height"] * shape["width"]
    groups = [[] for _ in range(num_groups)]
    loads = [0] * num_groups
    for index in sorted(indices, key=costs.__getitem__, reverse=True):
        group = loads.index(min(loads))
        groups[group].append(index)
        loads[group] += costs[index]
    return indices, groups


def _reward_health(url: str) -> dict:
    if not url.endswith("/score"):
        raise ValueError("--reward-url must point to the VideoReward /score endpoint.")
    # Match the scoring client's direct connection even in Pods with HTTP_PROXY set.
    with build_opener(ProxyHandler({})).open(url.removesuffix("/score") + "/health", timeout=15) as response:
        health = json.load(response)
    if (
        health.get("status") != "ok"
        or health.get("protocol_version") != "1"
        or set(health.get("dimensions", [])) != set(METRICS[1:])
    ):
        raise RuntimeError(f"VideoReward returned an incompatible health response: {health}")
    return health


def _worker_env(gpu_pair: str) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("RAY_ADDRESS", "MASTER_ADDR", "MASTER_PORT", "VLLM_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu_pair, PYTHONUNBUFFERED="1")
    return env


def _stop_workers(processes: list[subprocess.Popen]) -> None:
    # Each evaluator owns a process group including its TP ranks.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 5
            for process in processes:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
    for process in processes:
        process.wait()


def _generate_and_score(
    args,
    output: Path,
    adapter: Path,
    groups: list[list[int]],
    source_dir: Path | None = None,
    *,
    sft: bool = False,
    output_short_edge: int | None = None,
    on_progress=None,
) -> None:
    running = []
    try:
        for number, (gpu_pair, rows) in enumerate(zip(args.gpus, groups, strict=True)):
            if not rows:
                continue
            worker_dir = output / f"group_{number}"
            log_path = worker_dir.with_suffix(".log")
            command = [
                sys.executable,
                "-m",
                f"{PACKAGE}.infer_minimax_h3_video_edit",
                "--model-path",
                str(args.model_path),
                "--lora-path",
                str(adapter),
                "--data-file",
                str(args.data_file),
                "--output-dir",
                str(worker_dir),
                "--validation-indices",
                ",".join(map(str, rows)),
                "--reward-url",
                args.reward_url,
                "--score-weights",
                *map(str, args.score_weights),
                "--tensor-parallel-size",
                "2",
                "--text-encoder-tp-size",
                "2",
                "--num-inference-steps",
                str(args.num_inference_steps),
                "--seed",
                "42",
                "--reference-image-short-edge",
                str(args.reference_image_short_edge),
                "--attention-backend",
                args.attention_backend,
            ]
            if source_dir is not None:
                command.extend(["--validation-source-dir", str(source_dir)])
            if sft:
                command.append("--validation-sft")
            if output_short_edge is not None:
                command.extend(["--validation-output-short-edge", str(output_short_edge)])
            print(f"GPU {gpu_pair}: rows {rows}, log {log_path}", flush=True)
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=_worker_env(gpu_pair),
                    start_new_session=True,
                )
            running.append((process, log_path))
        while True:
            if on_progress is not None:
                on_progress()
            statuses = [process.poll() for process, _ in running]
            for (_, log_path), status in zip(running, statuses, strict=True):
                if status not in (None, 0):
                    raise RuntimeError(f"Validation worker exited with status {status}. See {log_path}")
            if None not in statuses:
                return
            time.sleep(1)
    except BaseException:
        _stop_workers([process for process, _ in running])
        raise


def _aggregate(output: Path, indices: list[int], groups: list[list[int]]) -> dict:
    rows = {}
    for number, group in enumerate(groups):
        for index in group:
            report = Path(f"group_{number}/row_{index}.json")
            record = json.loads((output / report).read_text())
            if record["row_index"] != index or index in rows:
                raise ValueError(f"Unexpected or duplicate validation row in {report}")
            metrics = {name: record[name] for name in METRICS}
            if not all(type(v) in (int, float) and math.isfinite(v) for v in metrics.values()):
                raise ValueError(f"Invalid reward in {report}")
            rows[index] = {"row_index": index, "report": str(report), **metrics}
    if set(rows) != set(indices):
        raise ValueError("Incomplete validation results")
    means = {name: statistics.fmean(row[name] for row in rows.values()) for name in METRICS}
    return {"mean": means, "val-aggregate/reward/mean": means["score"], "samples": [rows[i] for i in indices]}


def _validation_config(args, checkpoint, indices, groups, health, *, sft):
    return {
        "checkpoint": str(checkpoint),
        "policy": "v6_sft" if sft else "rl",
        "reference_video_short_edge": os.environ.get("H3_REFERENCE_VIDEO_SHORT_EDGE", "native"),
        "output_short_edge": args.output_short_edge,
        "adapter": args.adapter,
        "base_model": str(args.model_path.resolve()),
        "data_file": str(args.data_file.resolve()),
        "indices": indices,
        "seed": 42,
        "num_inference_steps": args.num_inference_steps,
        "reference_image_short_edge": args.reference_image_short_edge,
        "attention_backend": args.attention_backend,
        "reward_url": args.reward_url,
        "reward_model": health,
        "score_weights": args.score_weights,
        "gpu_pairs": args.gpus,
        "rows_by_group": groups,
    }


def _evaluate_checkpoint(
    args: argparse.Namespace,
    checkpoint: Path,
    output: Path,
    indices: list[int],
    groups: list[list[int]],
    health: dict,
    source_dir: Path | None = None,
    *,
    sft: bool = False,
    on_progress=None,
) -> None:
    print(f"Offline validation: {output}", flush=True)
    config = _validation_config(args, checkpoint, indices, groups, health, sft=sft)
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="weights_", dir=output) as work:
        adapter = args.template
        if not sft:
            adapter = Path(work) / "adapter"
            export_env = _worker_env("")
            export_env.setdefault("OMP_NUM_THREADS", "4")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    f"{PACKAGE}.export_video_edit_rl_adapter",
                    "--actor-dir",
                    str(checkpoint / "actor"),
                    "--adapter",
                    args.adapter,
                    "--template",
                    str(args.template),
                    "--output-dir",
                    str(adapter),
                ],
                env=export_env,
                check=True,
            )
        _generate_and_score(
            args, output, adapter, groups, source_dir, sft=sft, output_short_edge=args.output_short_edge,
            on_progress=on_progress,
        )
    summary = {**config, **_aggregate(output, indices, groups)}
    pending = output / "summary.json.tmp"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pending.replace(output / "summary.json")
    print(f"Mean reward: {summary['mean']['score']:.6f}. Saved {output / 'summary.json'}", flush=True)


def _completed_checkpoints(directory: Path, steps: list[int] | None) -> list[Path]:
    completed = {
        int(match[1]): path
        for path in directory.glob("global_step_*")
        if (match := re.fullmatch(r"global_step_(\d+)", path.name))
        and (path / "actor").is_dir()
        and (path / "data.pt").is_file()
    }
    if steps is not None and (missing := set(steps) - completed.keys()):
        raise ValueError(f"Requested checkpoints missing or incomplete in {directory}: {sorted(missing)}")
    if not completed:
        raise ValueError(f"No completed global_step_N checkpoints in {directory}")
    return [completed[step] for step in sorted(completed if steps is None else set(steps))]


def main() -> None:
    """Evaluate a saved policy or a snapshot of the completed checkpoints in a run."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path, help="Training run directory, global_step_N directory, or its actor.")
    parser.add_argument("--steps", type=int, nargs="+", help="Evaluate these saved steps when given a training run.")
    parser.add_argument("--gpus", type=_gpu_pairs, default="1,2,3,4,5,6", help="Four or six local GPUs in TP pairs.")
    parser.add_argument("--compare-sft", action="store_true", help="Also score the warm-start SFT on the same rows.")
    parser.add_argument("--reuse-sft", type=Path, help="Use a completed v6_sft directory for --compare-sft.")
    parser.add_argument("--live-html", action="store_true", help="Publish RUN_DIR/validation.html during the sweep.")
    parser.add_argument("--output-short-edge", type=int, help="Set the generated video's short edge.")
    parser.add_argument("--reward-gpu", type=int, default=7, help="Local GPU for the sweep's dedicated reward model.")
    parser.add_argument("--reward-python", type=Path, help="Python executable in the VideoReward environment.")
    parser.add_argument("--adapter", choices=["default", "old"], default="default", help="default is current policy.")
    parser.add_argument("--output-root", type=Path, help="Parent for new runs; defaults to RUN_DIR/offline_validation.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True, help="V6 SFT adapter directory for layout metadata.")
    parser.add_argument("--data-file", type=Path, required=True, help="Prepared V6 validation parquet.")
    parser.add_argument("--reward-url", required=True, help="Training reward endpoint identifying the scorer to use.")
    parser.add_argument("--score-weights", nargs=3, type=float, default=[1, 1, 1], metavar=("IF", "SF", "VQ"))
    parser.add_argument("--num-samples", type=int, default=4, help="Fixed validation subset size; 0 uses all rows.")
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--reference-image-short-edge", type=int, default=2048)
    parser.add_argument("--attention-backend", default="TORCH_SDPA")
    args = parser.parse_args()
    if args.live_html and not args.reuse_sft:
        parser.error("--live-html requires --reuse-sft")
    if args.reuse_sft and not args.compare_sft:
        parser.error("--reuse-sft requires --compare-sft")
    path = args.checkpoint.resolve()
    if path.name == "actor":
        path = path.parent
    sweep = (path / "checkpoints").is_dir()
    if sweep:
        run_dir = path
        checkpoints = _completed_checkpoints(run_dir / "checkpoints", args.steps)
        if not args.compare_sft and (args.reward_gpu < 0 or str(args.reward_gpu) in ",".join(args.gpus).split(",")):
            parser.error("--reward-gpu must be a separate, nonnegative local GPU index")
    else:
        if args.steps:
            parser.error("Pass a training run directory to select multiple --steps")
        if not re.fullmatch(r"global_step_[0-9]+", path.name) or not (path / "actor").is_dir():
            parser.error(f"Expected a training run or a saved global_step_N directory at {path}")
        if not (path / "data.pt").is_file():
            parser.error(f"Checkpoint save is incomplete: missing {path / 'data.pt'}")
        checkpoints = [path]
        run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    if args.num_inference_steps < 2:
        parser.error("--num-inference-steps must be at least 2")
    if any(w < 0 for w in args.score_weights) or not 0 < sum(args.score_weights) < math.inf:
        parser.error("--score-weights must be nonnegative and have a positive finite sum")
    root = (args.output_root or run_dir / "offline_validation").resolve()
    if root.is_relative_to(run_dir / "checkpoints") or any(root.is_relative_to(p) for p in checkpoints):
        parser.error("Choose an output directory outside the checkpoints.")
    indices, groups = _validation_groups(args.data_file, args.num_samples, len(args.gpus))
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{'sweep' if sweep else path.name}_{args.adapter}_{datetime.now():%Y%m%d_%H%M%S}_"
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    if args.compare_sft:
        from .summarize_offline_validation import summarize_offline_validation

        health = _reward_health(args.reward_url)
        completed = []
        page = None
        policies = [("v6_sft", args.template.resolve()), *((ckpt.name, ckpt) for ckpt in checkpoints)]
        for policy, weights in policies:
            policy_dir = output / policy
            if policy == "v6_sft" and args.reuse_sft:
                baseline = args.reuse_sft.resolve()
                summary = json.loads((baseline / "summary.json").read_text())
                expected = _validation_config(args, weights, indices, groups, health, sft=True)
                for field, value in expected.items():
                    if field not in ("gpu_pairs", "rows_by_group", "reward_url") and summary.get(field) != value:
                        raise ValueError(f"Cannot reuse {baseline}: {field} differs.")
                if sorted(sample["row_index"] for sample in summary["samples"]) != sorted(indices):
                    raise ValueError(f"Incomplete SFT baseline in {baseline}")
                for sample in summary["samples"]:
                    report = baseline / sample["report"]
                    record = json.loads(report.read_text())
                    for field in ("generated_video", "source_preview"):
                        media = report.parent / record[field]
                        if not media.is_file():
                            raise FileNotFoundError(media)
                policy_dir.symlink_to(os.path.relpath(baseline, output), target_is_directory=True)
                print(f"Reusing {len(indices)} SFT scores and videos from {baseline}", flush=True)
                if args.live_html:
                    from .live_validation_page import LiveValidationPage

                    page = LiveValidationPage(run_dir, output, checkpoints, baseline)
                    print(f"Live validation page: {run_dir / 'validation.html'}", flush=True)
            else:
                policy_dir.mkdir()
                progress = None
                if page is not None:
                    step = int(weights.name.removeprefix("global_step_"))
                    progress = partial(page.refresh, step, f"正在评测第 {step} 步。")
                    progress(force=True)
                try:
                    _evaluate_checkpoint(
                        args, weights, policy_dir, indices, groups, health, output / "sources",
                        sft=policy == "v6_sft", on_progress=progress,
                    )
                except BaseException:
                    if page is not None:
                        page.refresh(step, f"第 {step} 步评测中断，请查看该步的 group 日志。", force=True, finished=True)
                    raise
                if progress is not None:
                    progress(force=True)
            completed.append(policy_dir)
            summarize_offline_validation(output, completed)
        pointer = output / ".latest_complete.json.tmp"
        pointer.write_text(json.dumps({"run": output.name}) + "\n")
        pointer.replace(root / "latest_complete.json")
        if page is not None:
            page.refresh(step, "全部 checkpoint 已完成。", force=True, finished=True)
        print(f"Validation means and paired scores: {output / 'reward_trend.csv'}, {output / 'paired_samples.csv'}")
        return
    if not sweep:
        _evaluate_checkpoint(args, path, output, indices, groups, _reward_health(args.reward_url))
        return

    from .offline_reward_service import dedicated_reward_service
    from .summarize_offline_validation import summarize_offline_validation

    print(f"Comparing {[p.name for p in checkpoints]} on {len(indices)} fixed rows in {output}", flush=True)
    completed = []
    with dedicated_reward_service(output, str(args.reward_gpu), args.reward_url, args.reward_python) as local_url:
        args.reward_url = local_url
        health = _reward_health(local_url)
        for checkpoint in checkpoints:
            step_dir = output / checkpoint.name
            step_dir.mkdir()
            _evaluate_checkpoint(args, checkpoint, step_dir, indices, groups, health, output / "sources")
            completed.append(step_dir)
            summarize_offline_validation(output, completed)
            print(f"Updated {output / 'reward_trend.csv'}", flush=True)


if __name__ == "__main__":

    def _terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    main()
