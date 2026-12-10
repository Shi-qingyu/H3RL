# MiniMax-H3 视频编辑 RL 训练（480p）

Last updated: 12/10/2026

当前训练用 DiffusionNFT 微调 MiniMax-H3 的 V6 SFT LoRA，任务是按指令移除视频中的人物。4 台训练机各提供 8 张 GPU，独立的奖励机提供 1 张 GPU。**沿用现有环境和数据时，直接从第 3 节开始。**

## 1. 安装训练环境

训练节点需要 `uv`、支持 CUDA 13 的 NVIDIA 驱动和可执行的 `ffmpeg`。4 台训练机共用下列仓库、模型、数据和输出路径，奖励机也要能读取相同路径的源视频。首次在一台训练机上安装共享环境即可。[GPU 安装说明](install.md)

```bash
cd /mnt/geminihzceph/qingyushi/projects/rl/verl-omni
bash setup_uv.sh train
source .venv/bin/activate
```

安装脚本默认使用 Python 3.12 和 vLLM 0.30.0。已有可用的 `.venv` 时，只需激活环境。

## 2. 准备模型和数据（仅在 head 上操作）

```bash
cd /mnt/geminihzceph/qingyushi/projects/rl/verl-omni
source .venv/bin/activate
export H3_SCRIPTS="$PWD/examples/diffusionnft_trainer/minimax_h3"
source "$H3_SCRIPTS/video_edit_v6.env"
export TRAIN_480="$V6_OUTPUT_DIR/train_passerby_remove_480p_min22.parquet"
```

| 配置项 | 当前默认路径 | 用途 |
| --- | --- | --- |
| `H3_BASE_MODEL_PATH` | `/mnt/geminihzceph/public/model/MiniMax-H3` | H3 基座，含 `Ref2VA/` 和 `transformer_ref/`。 |
| `V6_RELEASE_DIR` | `/mnt/geminihzceph/toddhu/DiffSynthStudio/artifacts/h3_sft_v6/training_release_native_v5_20261029_r1` | V6 发布清单目录。 |
| `H3_SFT_CHECKPOINT` | `$V6_RELEASE_DIR/runs/world128_lr1e4_2ep/step-1626-ema.safetensors` | RL 训练的初始 SFT 权重。 |
| `V6_OUTPUT_DIR` | `$PWD/outputs/minimax_h3_video_edit_v6` | 共享输出根目录，`$PWD` 指上面的仓库根目录。 |
| `LORA_WARMSTART_PATH` | `$V6_OUTPUT_DIR/sft_lora` | 转换后的 SFT LoRA，缺失时由训练入口生成。 |
| `DATA_DIR` | `$V6_OUTPUT_DIR/data_all_passerby_remove` | 原始分辨率的 `train.parquet`、`test.parquet` 和 `conversion_manifest.json`。 |
| `TRAIN_480` | `$V6_OUTPUT_DIR/train_passerby_remove_480p_min22.parquet` | 实际训练表，含编辑指令、源视频绝对路径和生成尺寸。 |

当前共享目录已备好模型和数据，可直接进入第 3 节。迁移机器时，基座路径需修改 `H3_BASE_MODEL_PATH` 的赋值，发布清单和 SFT 权重路径可在加载配置前用环境变量指定。[V6 路径配置](../../examples/diffusionnft_trainer/minimax_h3/video_edit_v6.env)

**首次生成原始数据。** 转换器从发布目录读取 `task_metadata.jsonl` 和 `cache_index.tsv`，从 `/mnt/geminihzceph/toddhu/DiffSynthStudio/artifacts/h3_sft_v6/native_v5_recompute_25994_20261028` 读取 `frozen_training.jsonl`、`PROVENANCE.jsonl` 和各 lane 的 `validation.jsonl`。当前共享挂载缺少 `full/lane-001/validation.jsonl`，可直接复用已有的 `DATA_DIR`。在备齐原始文件的机器上，下面的命令按源视频分组切分 `passerby_remove` 样本。本次发布有 1,638 条训练样本和 86 条验证样本。[V6 数据来源与字段](../../examples/diffusionnft_trainer/minimax_h3/README_video_edit_v6.md)

```bash
python "$H3_SCRIPTS/prepare_video_edit_v6_data.py" \
  --release-dir "$V6_RELEASE_DIR" --frozen-manifest "$V6_FROZEN_MANIFEST" \
  --provenance "$V6_PROVENANCE_MANIFEST" --output-dir "$DATA_DIR"
```

**首次生成 480p 训练表。** 从训练集保留有效帧数至少为 22 的视频，把生成尺寸设为横屏 864×480 或竖屏 480×864，沿用原始视频和 24 FPS。当前版本留下 1,634 条样本。仅在 `TRAIN_480` 文件缺失时执行。

```bash
python - <<'PY'
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

table = pq.read_table(Path(os.environ["DATA_DIR"]) / "train.parquet")
rows = []
for row in table.to_pylist():
    info = row["extra_info"]
    if info["source_valid_frames"] < 22:
        continue
    shape = info["rollout_shape"]
    shape["height"], shape["width"] = (480, 864) if shape["width"] > shape["height"] else (864, 480)
    rows.append(row)

with Path(os.environ["TRAIN_480"]).open("xb") as output:
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), output, row_group_size=500)
print(f"已写入 {len(rows)} 条训练样本")
PY
```

## 3. 奖励机启动 VideoReward

执行命令前，将 `head_ip`、`worker1_ip` 至 `worker3_ip`、`reward_ip` 替换为对应机器的实际地址。`head_port` 是 Ray head 的监听端口，`reward_port` 是 VideoReward 的 HTTP 端口，两者应与 `scripts/train/train.sh` 中的配置一致。

奖励服务的评分地址为 `http://reward_ip:reward_port/score`。先在 head 上检查已有服务，返回的 `status` 应为 `ok`，`checkpoint` 应指向下方的 `checkpoint-116`。两者匹配即可进入第 4 节。

```bash
curl -fsS http://reward_ip:reward_port/health
```

需要启动服务时，仅在奖励机 `reward_ip` 执行以下命令，并保持进程运行。首次安装奖励环境需要 CUDA Toolkit 和 C++ 编译器。这里显式传入 32 卡实验配套验证记录的 `checkpoint-116`，服务脚本自身的默认值是较早的 `checkpoint-288`。

```bash
cd /mnt/geminihzceph/qingyushi/projects/rl/verl-omni
export VIDEO_REWARD_ROOT=/mnt/geminihzceph/qingyushi/projects/reward_model/VideoReward
export VIDEO_REWARD_CHECKPOINT="$VIDEO_REWARD_ROOT/checkpoints/three_dim_hq_final_20261124T103616Z/train/checkpoint-116"
test -x .venv-video-reward/bin/python || bash setup_uv.sh reward
.venv-video-reward/bin/python examples/diffusionnft_trainer/minimax_h3/serve_video_edit_reward.py \
  --source-root "$VIDEO_REWARD_ROOT" --checkpoint "$VIDEO_REWARD_CHECKPOINT" \
  --device cuda:0 --host reward_ip --port reward_port
```

## 4. 四台训练机分别怎么启动

**四台训练机各执行一次。** 每台在自己的终端激活训练环境，加载与训练脚本相同的 Ray 认证配置。GPU 数量应为 8，token 文件应可读。

```bash
cd /mnt/geminihzceph/qingyushi/projects/rl/verl-omni
source .venv/bin/activate
export RAY_ADDRESS=head_ip:head_port
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="$PWD/outputs/minimax_h3_video_edit_v6/gemini_1885013190_24gpu/.ray-token"
unset RAY_AUTH_TOKEN
test -r "$RAY_AUTH_TOKEN_PATH"
python -c 'import torch; print(torch.cuda.device_count())'
```

**已有 Ray 集群**时，在 head 运行 `ray status --address="$RAY_ADDRESS"`。若已显示 4 个活跃节点、总计 32 张 GPU，直接跳到下方“提交训练”。若仅缺某台 worker，只在那台机器执行对应的加入命令。

**新建 Ray 集群**时，先在 head 执行第一行。等终端显示 `Ray runtime started`，再在三台 worker 的终端各执行自己的那一行。

| 执行机器 | 在该机器的终端运行 |
| --- | --- |
| Head · `head_ip` | `ray start --head --node-ip-address=head_ip --port=head_port --num-gpus=8` |
| Worker 1 · `worker1_ip` | `ray start --address="$RAY_ADDRESS" --node-ip-address=worker1_ip --num-gpus=8` |
| Worker 2 · `worker2_ip` | `ray start --address="$RAY_ADDRESS" --node-ip-address=worker2_ip --num-gpus=8` |
| Worker 3 · `worker3_ip` | `ray start --address="$RAY_ADDRESS" --node-ip-address=worker3_ip --num-gpus=8` |

**提交训练（仅 head）。** 确认 4 个节点已注册、32 张 GPU 可供本次作业使用后，在 `head_ip` 提交一次训练。三个 worker 上的 Ray 进程会自动接收任务。

```bash
ray status --address="$RAY_ADDRESS"
```

```bash
bash scripts/train/train_source_480p.sh
```

训练入口从共享目录 `$V6_OUTPUT_DIR/gemini_1885013190_24gpu/diagnostics/rollout-20261120-112626-vJfc1J/bin` 加载 FFmpeg 包装脚本，每台训练机的 `PATH` 还需能找到实际的 `ffmpeg`。若调度器重新分配了 IP，使用新节点的地址，并同步更新 `train.sh` 中写定的 Ray、认证文件和奖励服务配置。[32 卡训练配置](../../scripts/train/train.sh)

启动时 head 会打印本次训练目录 `$V6_OUTPUT_DIR/rl_source_and_output_480p_32gpu_*`。其中 `train.log` 记录损失和奖励，`checkpoints/global_step_*` 保存权重，`rollout_data/` 保存源视频与生成结果。每次启动默认从 V6 SFT LoRA 开始新训练。

## 5. 常用超参数

下表列出 32 卡入口最终生效的参数。可以在启动命令末尾用 Hydra 参数覆盖默认值。下面的命令将学习率改为 `1e-4`，训练 20 步。[480p 启动脚本](../../scripts/train/train_source_480p.sh)

```bash
bash scripts/train/train_source_480p.sh trainer.total_training_steps=20 actor_rollout_ref.actor.optim.lr=1e-4
```

| 参数 | 当前值 | 含义 |
| --- | --- | --- |
| `actor_rollout_ref.actor.optim.lr` | `3e-4` | LoRA 学习率，当前 SFT 适配器的 rank 和 alpha 均为 32。 |
| `data.train_batch_size` / `actor_rollout_ref.rollout.n` | `4` / `4` | 每轮取 4 条指令，每条生成 4 个候选视频，共评分 16 个。 |
| `INFER_STEPS` / `algorithm.timestep_fraction` | `20` / `0.5` | 每个候选去噪 20 步，训练使用一半的时间步。 |
| Actor 序列并行 / rollout 张量并行 | `8` / `2` | 每个训练序列并行组用 8 张卡，每个生成副本用 2 张卡。 |
| `VIDEO_REWARD_WEIGHTS` | `[1.0,1.0,1.0]` | 按指令遵循、源视频保真度、视觉质量的顺序取加权平均。权重在 `scripts/train/train.sh` 里设置。 |
| `trainer.total_training_steps` | `1000` | 训练总步数。 |
| `trainer.save_freq` / `trainer.rollout_data_save_freq` | `10` / `10` | 每 10 步分别保存 checkpoint 和生成样例。 |

同一份 480p 训练表也支持 DiffusionART，其启动命令、学习率和批量设置见 [H3 DiffusionART 配方](../../examples/diffusionart_trainer/minimax_h3/README.md)。

## 6. 用 ParetoSlider 训练可控的编辑策略

三维偏好 `[IF, SF, VQ]` 依次表示指令遵循、源视频保真度和视觉质量，三项非负且总和为 1。每轮为每条指令采样一组偏好，同组四个候选共享这组偏好。VideoReward 一次请求返回三项原始评分。每一项分别在候选组内标准化、裁剪，再映射到 DiffusionNFT 正分支的混合概率，最后按该组偏好加权合并三个概率。[ParetoSlider 论文 §4.1](https://arxiv.org/html/2604.20816v2#S4.SS1)

H3 采用论文中的时间嵌入条件化思路。对每个偏好分量取 `sin(πω)` 和 `cos(πω)`，将 6 个值传给 `6 → 32 → 2688` 的 SiLU 投影器，再把输出加到每个扩散时间步的 `temb`。各模态的 block AdaLN 和输出层都读取这个嵌入。末层零初始化，因此第一次 rollout 保持所选初始策略的输出。当前策略和旧策略各自维护投影器，冻结参考策略使用原始时间嵌入。论文的 LTX-2 视频实验使用了视频 token 的 FFN 残差注入。[论文中的架构选择 §4.2](https://arxiv.org/html/2604.20816v2#S4.SS2)

按第 3、4 节准备好集群和奖励服务后，在 head 提交。这个入口和 32 卡基线使用同一套 V6 SFT LoRA、`train_passerby_remove_480p_min22.parquet`、四条指令 × 四个候选以及 20 步采样。它会从 SFT 初始化，在 `pareto_nft_source_and_output_480p_32gpu_*` 下创建新的实验。历史运行 `rl_source_and_output_480p_32gpu_20261130_152134_GtT9z3` 从第 70 步恢复时切换到这张训练表。

```bash
bash scripts/train/train_pareto_480p.sh
```

每个候选的 `rollout_data/<step>/<i>.comparison.mp4` 左侧是源视频，右侧是编辑结果。右侧视频上方显示 Reward 和该候选生成时使用的 Omega（依次为 IF、SF、VQ，显示三位小数）。`rollout_data/<step>.jsonl` 的对应行保存完整精度的 `preference_weights` 和三项原始评分。默认配方的视频标题 Reward 对应三项评分的均值。

先跑两个更新并验证保存路径时，可以使用以下覆盖参数。

```bash
bash scripts/train/train_pareto_480p.sh trainer.total_training_steps=2 trainer.save_freq=1
```

也可以用历史运行第 540 步的已训练策略初始化新实验。下面的命令从 32 份模型分片中导出 `default` LoRA，写到历史目录之外。在启动脚本末尾覆盖 actor 的加载路径，训练的 `default`、初始 rollout 策略 `old`、冻结的 KL 参考策略 `reference` 都从这份 LoRA 开始。偏好投影的初始输出为零，优化器、数据游标和训练步数从头开始。

```bash
source .venv/bin/activate
source examples/diffusionnft_trainer/minimax_h3/video_edit_v6.env
baseline="$V6_OUTPUT_DIR/rl_source_and_output_480p_32gpu_20261130_152134_GtT9z3"
init_adapter="$V6_OUTPUT_DIR/pareto_init_GtT9z3_step_540"
python -m examples.diffusionnft_trainer.minimax_h3.export_video_edit_rl_adapter \
  --actor-dir "$baseline/checkpoints/global_step_540/actor" --adapter default \
  --template "$V6_OUTPUT_DIR/sft_lora" --output-dir "$init_adapter"
bash scripts/train/train_pareto_480p.sh "actor_rollout_ref.model.lora_adapter_path=$init_adapter"
```

从新实验选择一个 checkpoint，导出当前策略。下面的 `PARETO_RUN` 指启动时打印的目录，`STEP` 指该目录里已经保存的步数。

```bash
source .venv/bin/activate
source examples/diffusionnft_trainer/minimax_h3/video_edit_v6.env
python -m examples.diffusionnft_trainer.minimax_h3.export_video_edit_rl_adapter \
  --actor-dir "$PARETO_RUN/checkpoints/global_step_$STEP/actor" --adapter default \
  --template "$V6_OUTPUT_DIR/sft_lora" --output-dir "$PARETO_RUN/adapter_step_$STEP"
```

固定输入和 seed 扫描偏好时，在验证集上给每个偏好使用独立输出目录。这个例子读取第 0 行，沿用训练时的源视频短边 480 和 20 个去噪步，并保存三个原始分数供对照。将 `VIDEO_REWARD_URL` 设为第 3 节的评分地址。

```bash
for pref in '1 0 0' '0 1 0' '0 0 1' '0.333333 0.333333 0.333334'; do
  read -r -a weights <<< "$pref"
  H3_REFERENCE_VIDEO_SHORT_EDGE=480 python -m examples.diffusionnft_trainer.minimax_h3.infer_minimax_h3_video_edit \
    --model-path "$MODEL_PATH" --data-file "$DATA_DIR/test.parquet" \
    --lora-path "$PARETO_RUN/adapter_step_$STEP" \
    --output-dir "$PARETO_RUN/validation_${STEP}_${pref// /_}" \
    --validation-indices 0 --validation-output-short-edge 480 --reward-url "$VIDEO_REWARD_URL" \
    --num-inference-steps 20 --seed 42 --preference-weights "${weights[@]}"
done
```

`--preference-weights` 控制模型生成。`--score-weights` 只计算验证报告里的加权总分。比较控制效果时，按相同指令和 seed 配对，分别看 IF、SF 和 VQ 的变化。
