#!/usr/bin/env bash
# H3 Ref2VA DiffusionART on the V6 editing prompts, initialized from the V6 SFT LoRA.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../../.."
source "$script_dir/art_overrides.sh"

export V6_OUTPUT_DIR=${V6_OUTPUT_DIR:-$PWD/outputs/minimax_h3_video_edit_v6}
train_parquet=${TRAIN_PARQUET:-$V6_OUTPUT_DIR/train_passerby_remove_480p_min22.parquet}
if [[ ! -r "$train_parquet" ]]; then
    echo "Set TRAIN_PARQUET to a prepared H3 video-edit training parquet. File missing: $train_parquet" >&2
    exit 1
fi
export N_GPUS=${N_GPUS:-8} ACTOR_SP=${ACTOR_SP:-8} ROLLOUT_TP=${ROLLOUT_TP:-2}
export ROLLOUT_N=${ROLLOUT_N:-4} TEXT_ENCODER_TP=${TEXT_ENCODER_TP:-$ROLLOUT_TP}
train_nodes=${TRAIN_NODES:-1}
if (( train_nodes < 1 || N_GPUS < 1 || ACTOR_SP < 1 || ROLLOUT_TP < 1 ||
    N_GPUS % ACTOR_SP || N_GPUS % ROLLOUT_TP || ROLLOUT_N < 2 || ROLLOUT_N % 2 )); then
    echo "Use positive node/GPU counts, SP and TP divisors of N_GPUS, and an even ROLLOUT_N >= 2." >&2
    exit 2
fi
actor_dp=$((train_nodes * N_GPUS / ACTOR_SP))
prompts=${PROMPTS_PER_BATCH:-$actor_dp}
if (( prompts < 1 || (prompts * ROLLOUT_N / 2) % actor_dp )); then
    echo "Each update (PROMPTS_PER_BATCH * ROLLOUT_N / 2 candidates) must divide evenly over actor DP=$actor_dp." >&2
    exit 2
fi

export ACTOR_ATTN_BACKEND=${ACTOR_ATTN_BACKEND:-native}
export ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
export H3_AUTO_DIAGNOSTICS=${H3_AUTO_DIAGNOSTICS:-0}
export WANDB_RUN_ID=${WANDB_RUN_ID:-minimax_h3_diffusionart_video_edit_v6}
cluster_args=()
if (( train_nodes > 1 )); then
    : "${RAY_ADDRESS:?Set RAY_ADDRESS to the existing Ray cluster head}"
    : "${VIDEO_REWARD_URL:?Set VIDEO_REWARD_URL to a /score endpoint reachable from all nodes}"
fi
if [[ -n "${RAY_ADDRESS:-}" ]]; then
    cluster_args+=("+ray_kwargs.ray_init.address=$RAY_ADDRESS" ray_kwargs.ray_init.num_cpus=null)
fi
if [[ -n "${NCCL_NET:-}" ]]; then
    cluster_args+=("++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET=$NCCL_NET")
fi
if [[ -n "${FFBIN:-}" ]]; then
    cluster_args+=("++ray_kwargs.ray_init.runtime_env.env_vars.PATH=$FFBIN:\$PATH")
fi
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    mkdir -p -- "$V6_OUTPUT_DIR"
    OUTPUT_DIR=$(mktemp -d "$V6_OUTPUT_DIR/diffusionart_480p_XXXXXXXX")
fi
export OUTPUT_DIR
printf 'DiffusionART run directory: %s\n' "$OUTPUT_DIR"

exec bash examples/diffusionnft_trainer/minimax_h3/run_minimax_h3_video_edit_v6_lora.sh \
    "${art_overrides[@]}" \
    "data.train_files=$train_parquet" \
    "data.train_batch_size=$prompts" \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$prompts" \
    "actor_rollout_ref.actor.fsdp_config.fsdp_size=$N_GPUS" \
    "actor_rollout_ref.rollout.agent.num_workers=$((train_nodes * N_GPUS / ROLLOUT_TP))" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.H3_REFERENCE_VIDEO_SHORT_EDGE=\"${H3_REFERENCE_VIDEO_SHORT_EDGE:-480}\"" \
    '++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_offload_config={mode:layer,components:[dit,text_encoder],pin_memory:false}' \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.init_timeout=1800 \
    "trainer.nnodes=$train_nodes" \
    trainer.project_name=diffusion_art \
    trainer.experiment_name=minimax_h3_diffusionart_video_edit_v6 \
    "${cluster_args[@]}" \
    "$@"
