#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
v6="$PWD/outputs/minimax_h3_video_edit_v6"
export RUN_DIR="$v6/rl_source_and_output_480p_32gpu_20261130_152134_GtT9z3"
old="$v6/rl_480p_32gpu_newreward_20261124_193524_lV1qMu"
export SFT_BASELINE_DIR="$old/validation_step60_vs_v6_480p/global_step_60_default_20261127_193501_zw6m1pgt/v6_sft"
export VALIDATION_GPU_COUNT=${VALIDATION_GPU_COUNT:-6}

# A live page has one writer; each sweep keeps its own videos and score snapshots.
exec 9>"$RUN_DIR/.validation_html.lock"
flock -n 9 || { echo "A live validation sweep is already running in $RUN_DIR." >&2; exit 1; }
exec bash examples/diffusionnft_trainer/minimax_h3/run_step_vs_v6_validation_480p.sh \
    {10..120..10} --live-html
