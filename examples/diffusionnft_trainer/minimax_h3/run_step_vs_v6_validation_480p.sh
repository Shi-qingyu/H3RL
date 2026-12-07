#!/usr/bin/env bash
set -euo pipefail

# Use --all-steps or pass positional step numbers before the validator options.
steps=()
if [[ ${1:-} == --all-steps ]]; then
    shift
else
    while (( $# )) && [[ $1 != --* ]]; do
        [[ $1 =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Expected a numeric checkpoint step, got '$1'." >&2; exit 2; }
        steps+=("$1")
        shift
    done
    if (( ${#steps[@]} == 0 )); then
        steps=(70 80 90 100 110)
    fi
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../../.."
source "$script_dir/video_edit_v6.env"
run_dir="${RUN_DIR:-$V6_OUTPUT_DIR/rl_480p_32gpu_newreward_20261124_193524_lV1qMu}"

target=("$run_dir")
output_root="$run_dir/validation_sweep_vs_v6_480p"
default_gpu_count=6
if (( ${#steps[@]} == 1 )); then
    target=("$run_dir/checkpoints/global_step_${steps[0]}")
    output_root="$run_dir/validation_step${steps[0]}_vs_v6_480p"
    if [[ ${steps[0]} == 60 ]]; then default_gpu_count=4; fi
elif (( ${#steps[@]} )); then
    target+=(--steps "${steps[@]}")
fi
gpu_count=${VALIDATION_GPU_COUNT:-$default_gpu_count}
[[ $gpu_count == 4 || $gpu_count == 6 ]] || { echo "Expected 4 or 6 inference GPUs." >&2; exit 2; }
if [[ -z ${GPUS:-} ]]; then
    IFS=, read -ra assigned <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5}"
    if (( ${#assigned[@]} < gpu_count )); then
        echo "This evaluation needs $gpu_count visible GPUs." >&2
        exit 2
    fi
    GPUS=$(IFS=,; echo "${assigned[*]:0:gpu_count}")
fi
IFS=, read -ra selected <<< "$GPUS"
if (( ${#selected[@]} != gpu_count )); then
    echo "Set GPUS to $gpu_count comma-separated GPU IDs." >&2
    exit 2
fi

comparison=(--compare-sft)
if [[ -n ${SFT_BASELINE_DIR:-} || ${steps[*]} != 60 ]]; then
    if [[ -z ${SFT_BASELINE_DIR:-} ]]; then
        shopt -s nullglob
        summaries=("$run_dir"/validation_step60_vs_v6_480p/*/v6_sft/summary.json)
        if (( ${#summaries[@]} != 1 )); then
            echo "Set SFT_BASELINE_DIR to the completed step 60 v6_sft directory." >&2
            exit 2
        fi
        SFT_BASELINE_DIR=${summaries[0]%/summary.json}
    fi
    comparison+=(--reuse-sft "$SFT_BASELINE_DIR")
fi

export VIDEO_REWARD_URL="${VIDEO_REWARD_URL:-http://29.209.105.115:19085/score}"
export H3_REFERENCE_VIDEO_SHORT_EDGE=480
exec bash "$script_dir/run_minimax_h3_video_edit_v6_validation.sh" "${target[@]}" \
    "${comparison[@]}" --adapter default --gpus "$GPUS" --num-samples 0 --num-inference-steps 20 \
    --output-short-edge 480 --score-weights 1 1 1 --data-file "$DATA_DIR/test.parquet" \
    --template "$V6_OUTPUT_DIR/sft_lora" --output-root "$output_root" "$@"
