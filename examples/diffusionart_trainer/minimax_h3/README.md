# MiniMax-H3 video editing with DiffusionART

This recipe starts from the V6 SFT LoRA and trains H3 Ref2VA on the same source videos, instructions, shape sampler and three-head VideoReward service as the 480p editing run. It selects the `diffusion_art` loss and H3 adapters. Each prompt generates four candidates with the current LoRA. The trainer aggregates the scalar editing rewards across all four candidates and uses two disjoint halves of the rollout for consecutive optimizer updates. At each eligible denoising step, the actor averages separate losses over the generated video and audio features. The source video and any reference audio provide conditioning for replay. [Upstream H3 ART recipe](https://github.com/vanzll/DiffusionART/blob/3a04447ca36a5a5c2809f657c102776b6609abec/configs/examples/minimax_h3_art_lora.yaml)

## Run

Activate the H3 training environment and start the VideoReward service. The launcher uses the existing V6 data and SFT conversion tools, the prepared 480p parquet at `$V6_OUTPUT_DIR/train_passerby_remove_480p_min22.parquet`, and a 480-pixel source short edge. Set `TRAIN_PARQUET` to use another prepared H3 video-edit parquet with per-row rollout geometry. Training workers need access to the source media and FFmpeg. [V6 data and SFT preparation](../../diffusionnft_trainer/minimax_h3/README_video_edit_v6.md) · [Reward service setup](../../diffusionnft_trainer/minimax_h3/README_video_edit.md#start-the-reward-service)

From the repository root, run on one eight-GPU node with the reward service on its own GPU or host.

```bash
VIDEO_REWARD_URL=http://127.0.0.1:19085/score \
bash examples/diffusionart_trainer/minimax_h3/run_minimax_h3_video_edit_v6_lora.sh
```

For the current four-node layout, launch once on the Ray head. Supply the addresses used by your cluster and reward service.

```bash
export TRAIN_NODES=4 N_GPUS=8 ACTOR_SP=8 ROLLOUT_TP=2
export RAY_ADDRESS=ray-head.example.org:6379
export VIDEO_REWARD_URL=http://reward.example.org:19085/score
bash examples/diffusionart_trainer/minimax_h3/run_minimax_h3_video_edit_v6_lora.sh
```

Set `FFBIN` if workers need the existing H3 FFmpeg wrapper. Set `NCCL_NET=Socket` to use the transport from the current 32-GPU run. The launcher creates a fresh `diffusionart_480p_*` output directory under `V6_OUTPUT_DIR` and prints its path. Set `OUTPUT_DIR` to choose an ART run directory. Extra Hydra overrides follow the script name.

| Setting | Default | Effect |
|---|---|---|
| `ROLLOUT_N` | `4` | Even number of candidates per prompt, at least two. |
| `PROMPTS_PER_BATCH` | One prompt per actor data-parallel rank (`4` for the four-node layout) | Each optimizer update consumes half the candidates from every prompt. Its candidate count must divide evenly over the data-parallel ranks with microbatch size one. |
| `INFER_STEPS` | `20` | Denoising steps per candidate. The final ODE transition is excluded from the actor loss. |
| `TOTAL_TRAINING_STEPS` | `1000` | Rollout iterations. Each iteration with reward guidance performs two optimizer updates. A batch with zero guidance skips both updates. |
| `actor_rollout_ref.actor.optim.lr` | `1e-5` | Initial learning rate for the V6 LoRA. |

Under `actor_rollout_ref.actor.diffusion_loss`, `art_guidance_gain` controls the magnitude of the normalized reward direction (default `1.0`). The directional trust-region mask uses `art_reference_noise_level=0.8` and `kl_mask_threshold=1e-5`.

## Tiny GPU smoke

The Ref2VA test builds a tiny checkpoint, generates synthetic image-reference prompts, and scores the generated media locally. One rollout iteration exercises the two ART updates.

```bash
NUM_GPUS=2 ACTOR_SP=1 ROLLOUT_TP=1 bash tests/special_e2e/run_diffusionart_minimax_h3.sh
```
