#!/usr/bin/env bash
# One online Ref2VA rollout and both ART optimizer updates with tiny weights.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source examples/diffusionart_trainer/minimax_h3/art_overrides.sh

num_gpus=${NUM_GPUS:-2}
actor_sp=${ACTOR_SP:-1}
tp=${ROLLOUT_TP:-1}
if (( num_gpus < 1 || actor_sp < 1 || tp < 1 || num_gpus % actor_sp || num_gpus % tp )); then
    echo "ACTOR_SP and ROLLOUT_TP must be positive divisors of NUM_GPUS." >&2
    exit 2
fi
prompts=$((num_gpus / actor_sp))
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/h3-diffusionart-smoke.XXXXXXXX")
model=${TINY_MODEL_DIR:-$HOME/models/tiny-random/minimax-h3}
if [[ -e "$model" && ! -f "$model/tiny_checkpoint.json" ]]; then
    echo "TINY_MODEL_DIR must be a new directory or an existing tiny H3 checkpoint." >&2
    exit 1
fi
python3 tests/special_e2e/build_minimax_h3_tiny_random.py --output-dir "$model"
python3 tests/special_e2e/create_dummy_h3_data.py --task ref2va --local-save-dir "$run_dir/data" \
    --train-size "$prompts" --val-size 1
export VERL_OMNI_MINIMAX_H3_TINY_TEXT_CONFIG="$model/Ref2VA/text_encoder/config.json"
export PYTHONPATH="$PWD/tests/special_e2e/minimax_h3_tiny_patch${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 FLASHINFER_DISABLE_VERSION_CHECK=1

python3 -m verl_omni.trainer.main_diffusion "${art_overrides[@]}" \
    "data.train_files=$run_dir/data/train.parquet" "data.val_files=$run_dir/data/test.parquet" \
    "data.train_batch_size=$prompts" data.max_prompt_length=256 data.filter_overlong_prompts=false \
    "actor_rollout_ref.model.path=$model/Ref2VA" "actor_rollout_ref.model.config_path=$model/transformer" \
    +actor_rollout_ref.model.architecture=MiniMaxH3Pipeline actor_rollout_ref.model.trust_remote_code=false \
    actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 \
    'actor_rollout_ref.model.target_modules=[to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2]' \
    'actor_rollout_ref.model.fsdp_layer_prefixes=[transformer_blocks.,token_refiner.refiner_blocks.]' \
    actor_rollout_ref.model.attn_backend=native actor_rollout_ref.actor.strategy=fsdp2 \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$prompts" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$actor_sp" \
    actor_rollout_ref.rollout.name=vllm_omni actor_rollout_ref.rollout.n=2 \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$tp" \
    "actor_rollout_ref.rollout.agent.num_workers=$((num_gpus / tp))" \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA actor_rollout_ref.rollout.load_format=safetensors \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.pipeline.task=ref2va actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.pipeline.num_frames=22 actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.pipeline.height=160 actor_rollout_ref.rollout.pipeline.width=288 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.reference_image_short_edge=256 actor_rollout_ref.rollout.pipeline.video_flow_shift=12.0 \
    'actor_rollout_ref.rollout.pipeline.requested_outputs=[video_preview]' +actor_rollout_ref.rollout.pipeline.output_type=pt \
    "reward.custom_reward_function.path=$PWD/tests/special_e2e/wan22_dummy_reward.py" \
    reward.custom_reward_function.name=compute_score reward.num_workers=1 reward.reward_model.enable=false \
    'trainer.logger=[console]' trainer.project_name=verl-test trainer.experiment_name=minimax_h3_art_smoke \
    "trainer.default_local_dir=$run_dir/checkpoints" "trainer.n_gpus_per_node=$num_gpus" trainer.nnodes=1 \
    trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable \
    trainer.total_epochs=1 trainer.total_training_steps=1 "ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS:-40}" "$@" \
    2>&1 | tee "$run_dir/train.log"
grep -Eq 'actor/optimizer_steps_per_rollout:2(\.0+)?( |$)' "$run_dir/train.log" || {
    echo "Expected two ART optimizer updates. See $run_dir/train.log" >&2
    exit 1
}
