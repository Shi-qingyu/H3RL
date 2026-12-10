#!/usr/bin/env bash
# ParetoSlider with the same H3 SFT initialization and four-node 480p NFT recipe.
set -euo pipefail

export RUN_PREFIX=${RUN_PREFIX:-pareto_nft_source_and_output_480p_32gpu}
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_source_480p.sh" \
    actor_rollout_ref.model.external_lib=verl_omni.pipelines.minimax_h3_pareto_nft \
    actor_rollout_ref.model.algorithm=pareto_nft \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=pareto_nft \
    'actor_rollout_ref.actor.diffusion_loss.pareto_reward_keys=[reward/video_edit/instruction_following,reward/video_edit/source_fidelity,reward/video_edit/visual_quality]' \
    actor_rollout_ref.rollout.layered_summon=false \
    actor_rollout_ref.rollout.agent.default_agent_loop=minimax_h3_pareto_nft_agent \
    algorithm.norm_adv_by_std_in_grpo=true \
    algorithm.global_std=false \
    'trainer.rollout_data_extra_fields=[preference_weights]' \
    trainer.experiment_name=minimax_h3_video_edit_v6_pareto_nft \
    "$@"
