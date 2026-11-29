# APRS_Lab

主动视觉搜索研究项目。相机采集当前 RGB 和 PTZ 位姿，空间记忆将历史视野投影到 EgoSphere。VLM 以当前 RGB、EgoSphere 和目标描述为输入，返回相对转动或停止动作。项目同时提供 HOS 数据构建、教师空间监督生成，以及基于 LLaMA-Factory 的 Qwen3-VL-2B-Instruct 微调。

## 目录

```text
APRS_Lab/
├── camera/hikvision.py         海康 HCNetSDK、PTZ、FOV、稳定 RGB 帧
├── memory/                    ERP 投影、EgoSphere 融合及覆盖
├── models/                    VLM 客户端、双图推理、动作校验
├── data_builder/              HOS 转换、正式教师生成及续传
├── training/                  BF16、NF4 独立入口和共享 Qwen 模板
├── configs/                   训练配置及数据路径
├── datasets/
│   ├── raw/hos-sft/           HOS 原始局部图、全景及标注
│   ├── action_sft/            完整动作划分、EgoSphere 及 Action-200 恢复索引
│   └── spatial_sft/           Spatial-200、样本清单及教师生成记录
├── outputs/
│   ├── training/              本机训练产物及正式实验注册表
│   ├── spatial_supervision/   早期教师监督记录
│   └── provenance/            本机校验与迁移记录
├── reports/                   历史基座评估汇总与最终试训报告
├── requirements-overlay.txt   LLaMA-Factory 锁定依赖
├── RESEARCH.md
└── MIGRATION.md
```

本机的 `datasets/README.md` 记录数据来源、格式、划分和完整性检查。数据、逐条响应、权重、凭据、运行产物及 `reports/` 中的实验报告留在本机。项目外的 APRS_Lab_archive 保存旧适配器和 Checkpoint。

## 环境

从项目根目录运行 Python 模块。复用 qwen_vl 环境的 Python 3.12、PyTorch 2.13.0、TorchVision 0.28.0 和 bitsandbytes 0.50.2。相机、空间记忆及 VLM 客户端使用 NumPy、OpenCV、Requests 和 Pillow。教师端另用 Tokenizers。训练使用 LLaMA-Factory 0.9.5、Transformers 4.57.6、Accelerate 1.11.0 和 PEFT 0.18.1。

```bash
conda activate qwen_vl
python -m pip install --no-deps --target .deps -r requirements-overlay.txt
```

训练入口自动载入 `.deps/` 并开启 Hugging Face 离线模式。训练 YAML 中的 `model_name_or_path` 指向本机 BF16 权重。教师 token 统计的本地 `tokenizer.json` 可通过 `APRS_TOKENIZER_FILE` 或 `--tokenizer-file` 指定。需要时可用 `APRS_HOS_ROOT` 指定原始 HOS 根目录。程序在读取旧绝对图像引用时做根目录映射，保留原始清单的字节内容。

## 相机、空间记忆与 VLM

- `camera.hikvision.HikCamera` 接受主机、用户名、密码和端口，通过上下文管理器管理 SDK 会话。使用 `observe()` 同步 RGB、位姿和 FOV，`move_absolute()`、`move_relative()` 控制可见光通道 1 的 PTZ。通过构造参数 `sdk_dir` 或 `HIK_SDK_DIR` 配置 Linux x86_64 的海康 SDK。默认查找与项目同级的 `HCNetSDKV6.1.11.30_build20260805_linux64`。
- `memory.projection.perspective_to_erp()` 计算透视图到 ERP 的反向采样。`EgoSphere(center_on_initial_pan=True)` 与训练坐标对齐。用 `update()` 累计取景，`render()` 生成带网格和轨迹的模型输入，`mask` 和 `coverage` 分别返回覆盖掩码与有效 ERP 像素比例。
- `models.inference.check_service()` 检查端点和模型名，`infer_action()` 执行单步双图推理并校验回复。参数 `model` 选择训练协议，`served_model` 可以指定端点公布的不同模型名。默认本机端点为 `http://127.0.0.1:9001/v1`，可传 `base_url`。远程端点使用 HTTPS，可传 `backend="remote"` 和 `base_url`，或设置 `APRS_REMOTE_BASE_URL`。凭据通过 `ACTOR_API_KEY` 或 `DASHSCOPE_API_KEY` 设置。连续动作 yaw 正值向右，半圈使用 +180°，pitch 正值向上。

## 数据构建

```bash
python -m data_builder.prepare --help
python -m data_builder.spatial --help
python -m data_builder.spatial generate --help
```

`data_builder.prepare` 从 `datasets/action_sft/sft_dataset/` 的轨迹构建场景隔离的 ShareGPT 清单，默认输出到空的 `outputs/prepare/`。可用 `--source` 指定另一份已转换的轨迹。

`data_builder.spatial` 通过 `prepare` 固定初始样本和输入指纹，`generate` 调用教师或接续未完成样本，`extend` 扩展累计目标，`replace-failed` 留痕替换已达到失败上限的样本。默认使用 `datasets/spatial_sft/` 中的 v3 正式记录。新一轮独立生成可通过 `--dataset-dir` 指定新目录。使用远程教师时，配置 HTTPS 地址和 `DASHSCOPE_API_KEY`，也可在 `generate` 子命令传入 `--api-config`。续传校验来源清单、Prompt 哈希、输入图片和尝试日志。Action-200 和 Spatial-200 的动作沿用同一条专家标注。

## 微调

完整动作训练和 Spatial-200 分别读取 `datasets/action_sft/` 与 `datasets/spatial_sft/` 的注册表。Action-200 入口使用完整动作训练集和固定索引在临时目录恢复对照数据。训练使用同一 Qwen3-VL 聊天模板和 65,536–737,280 像素预算，结果写到 `outputs/training/`。

```bash
python -m training.train_lora
python -m training.train_qlora
python -m training.train_lora --config train_action_200
python -m training.train_lora --config train_spatial_200
```

需要单独导出 Action-200 时，运行 `python -m data_builder.action_control <空目录>`。

继续同一阶段可传 `--resume` 指向完整 Checkpoint。两步试训模式为 `smoke`，数据与标签掩码审计入口为 `python -m training.audit`。历史基座评估和试训报告见 `reports/`，迁移范围见 [MIGRATION.md](MIGRATION.md)。

### EXP001 正式 BF16 LoRA

在项目根目录执行。EXP001 使用完整 HOS Action-SFT 的 Train 和 Val，保留 Test 供后续评估。预检和试训使用下面的命令。

```bash
conda activate qwen_vl
exp_config=exp001_qwen3vl2b_hos_lora_r64
python -m training.train_lora prepare --config "$exp_config"
python -m training.audit --config "$exp_config"
python -m training.train_lora smoke --config "$exp_config"
```

启动正式训练。另开终端查看日志时，在项目根目录设置同一个 `exp_dir`。

```bash
exp_dir=outputs/training/EXP001_qwen3vl2b_hos_lora_r64
python -m training.train_lora train --config "$exp_config"
# 首次运行的实时日志
tail -n 100 -F "$exp_dir/logs/attempt-0001.log"
```

若运行中断，选择已有的最新完整 Checkpoint。每个 Epoch 结束后预期保存到第 270、540、810 步。

```bash
find "$exp_dir/checkpoints" -mindepth 2 -maxdepth 2 -type d -name 'checkpoint-*' | sort -V
# 以下以首次运行的第一个 Epoch Checkpoint 为例
python -m training.train_lora train --config "$exp_config" \
  --resume "$exp_dir/checkpoints/attempt-0001/checkpoint-270"
# 首次续训的实时日志
tail -n 100 -F "$exp_dir/logs/attempt-0002.log"
```

每次续训创建一个新的尝试目录，保留已有 Checkpoint 和日志。正式训练成功后，从 `$exp_dir/final_adapter/` 加载 LoRA Adapter 和配套的 Processor、Tokenizer。配置、数据指纹、指标及本次预检结果见 [EXP001 实验说明](RESEARCH.md)。

### EXP002 完整 HOS 全参微调

EXP002 对 Qwen3-VL-2B-Instruct 的视觉编码器、连接层和语言模型做 BF16 全参微调，关闭量化和 Offload。默认双卡 ZeRO-3、单卡 Batch Size 1、Global Batch Size 8、梯度累积 4、学习率 `1e-5`、Cosine Scheduler、Warmup Ratio `0.03`、Gradient Checkpointing 和 SDPA。每轮 270 次优化器更新，默认 3 轮共 810 次，`--epochs 6` 对应 1,620 次。数据、Prompt、模板、双图顺序、像素预算和 Cutoff 沿用 EXP001。

默认优化器为 PyTorch 原生 `adamw_torch_fused`。启动器设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，可通过预设 `PYTORCH_CUDA_ALLOC_CONF` 或新版别名 `PYTORCH_ALLOC_CONF` 覆盖。启动日志列出有效轮数、总更新次数、续训起始步、保存策略和优化器。

#### 双 RTX 5090 服务器环境

在服务器的持久化盘运行。优先选用供应商已验证的 RTX 5090 驱动和 PyTorch 环境，并激活其中的 Python。RTX 5090 的计算能力为 12.0，需要支持该卡的宿主机驱动，以及支持 `sm_120` 的 PyTorch CUDA 12.8 或更新构建。 [NVIDIA RTX 5090 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html) · [PyTorch Blackwell 支持](https://pytorch.org/blog/pytorch-2-7/)

```bash
nvidia-smi
cd /root/sj-tmp
git clone git@github.com:xiaofeng630/APRS_Lab.git
cd APRS_Lab
```

已有匹配的 PyTorch、TorchVision 和 TorchAudio 环境时跳过此段。需要新建环境时，下面是 CUDA 12.8 的一组配对。其他 CUDA 构建按官方配对表选择来自同一 CUDA wheel 索引的三个包。 [PyTorch 版本配对及安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128
```

按已安装版本生成 pip 约束。遇到依赖冲突时 pip 会报错，已有 PyTorch 组件不会被自动替换。DeepSpeed 示例使用双 3090 验证过的版本，也可采用服务器已验证的版本。安装默认关闭 DeepSpeed 自定义算子的预编译。 [DeepSpeed 安装文档](https://www.deepspeed.ai/tutorials/advanced-install/)

```bash
exp002_constraints=$(mktemp)
python - <<'PY' > "$exp002_constraints"
from importlib.metadata import version

for package in ("torch", "torchvision", "torchaudio"):
    print(f"{package}==={version(package)}")
PY
DS_BUILD_OPS=0 python -m pip install -c "$exp002_constraints" -r requirements-overlay.txt \
  deepspeed==0.20.1 hjson ninja py-cpuinfo psutil einops msgpack modelscope
python -m pip check
rm "$exp002_constraints"
CUDA_VISIBLE_DEVICES= python -m training.train_full check-env --strategy zero3
```

`check-env` 会导入三个 PyTorch 组件，检查 CUDA 构建和版本声明，并导入完整的 LLaMA-Factory SFT workflow。若 TorchAudio 报 `libcudart.so.13` 缺失，先核对 PyTorch 的 CUDA 构建。对 PyTorch `2.8.0+cu128`，可从同索引安装 `torchaudio==2.8.0+cu128` 后重跑检查。

#### 下载、预检、Smoke Test 和正式训练

```bash
export APRS_MODEL_PATH=/root/sj-tmp/models/Qwen3-VL-2B-Instruct
dataset_download=/root/sj-tmp/APRS_Lab_Datasets
modelscope download --model Qwen/Qwen3-VL-2B-Instruct --local_dir "$APRS_MODEL_PATH"
modelscope download --dataset xiaofeng630/APRS_Lab_Datasets --local_dir "$dataset_download"

# 新检出目录接入下载的 datasets/ 或解压 datasets.zip。已配置 datasets/ 时跳过此段。
if [ -f "$dataset_download/datasets/action_sft/dataset_info.json" ]; then
  ln -s "$dataset_download/datasets" datasets
elif [ -f "$dataset_download/action_sft/dataset_info.json" ]; then
  ln -s "$dataset_download" datasets
else
  unzip -n "$dataset_download/datasets.zip"
fi
export APRS_HOS_ROOT="$PWD/datasets/raw/hos-sft"
export CUDA_VISIBLE_DEVICES=0,1

python -m training.train_full plan --strategy zero3 --gpus 2 --epochs 3
python -m training.train_full preflight --strategy zero3 --gpus 2
python -m training.train_full smoke --strategy zero3 --gpus 2
python -m training.train_full train --strategy zero3 --gpus 2 --epochs 3
```

模型路径按 `--model-path`、`APRS_MODEL_PATH`、YAML 的 `model_name_or_path` 顺序解析，`--config` 可指定另一份 EXP002 YAML。旧图像路径在读取时映射到服务器目录。预检核对 Train、Val、Test 的图像引用，预期分别为 4,320、574、642。预检报告 NVIDIA 驱动、PyTorch CUDA 构建及架构、NCCL 和可用的 DeepSpeed 诊断，并实际运行 BF16、Fused AdamW 和 NCCL All-Reduce。

Smoke 默认使用 Train、Val 各 16 条，检查两次优化器更新、三类组件参数变化和验证 Loss。可用 `--strategy single --gpus 1`、`--strategy ddp --gpus 2` 或 `--strategy zero2 --gpus 2` 切换策略，预检、Smoke 和正式训练应使用同一策略及可见卡。梯度累积按 GPU 数和单卡批次计算，要求全局批次可整除。

正式运行每 Epoch 评估，默认用 `save_strategy: "no"` 和 `save_only_model: true`。训练结束时所有 rank 参与 Trainer 保存，ZeRO-3 汇聚 16-bit 权重。启动器校验 safetensors、执行 CPU 重载和文本前向，随后将 BF16 Transformers 模型、Tokenizer 和 Processor 发布到 `outputs/training/EXP002_qwen3vl2b_hos_full/final_model/`，再移除尝试目录内重复的最终权重。Smoke 的产物在 `outputs/training/EXP002_qwen3vl2b_hos_full-smoke/zero3-2gpu/`，模型在 `final_model/attempt-*`。 [Transformers DeepSpeed 集成](https://huggingface.co/docs/transformers/v4.57.0/deepspeed)

`logs/attempt-*.log` 保存汇总日志，`logs/attempt-*-ranks/` 保存各 rank 的日志。`metrics/attempt-*/distributed.json` 保存训练 Loss、验证 Loss、学习率、梯度范数、吞吐量和逐卡峰值显存。实验目录记录配置快照、依赖版本、Git 提交、基座模型和数据集指纹。失败现场会保留。重新开始时可用 `--run-dir outputs/training/EXP002_5090_retry` 指定新目录。

#### 可选的 Checkpoint、续训和 CPU 导出

初次启动时加 `--save-checkpoints`。正式训练每 Epoch 保存完整训练状态，Smoke 则每步保存。续训沿用原模型、数据、依赖、配置、策略和卡数，创建新尝试目录。双 3090 实测完整 DeepSpeed Checkpoint 约 28 GB，最终 BF16 模型约 4 GB。

```bash
exp_dir=outputs/training/EXP002_5090_checkpoints
python -m training.train_full train --run-dir "$exp_dir" --epochs 3 --save-checkpoints
# 首次尝试在第一个 Epoch 后中断时，可从第 270 步恢复。
python -m training.train_full train --run-dir "$exp_dir" --epochs 3 --save-checkpoints \
  --resume "$exp_dir/checkpoints/attempt-0001/checkpoint-270"

CUDA_VISIBLE_DEVICES= python -m training.train_full export --run-dir "$exp_dir" \
  --checkpoint "$exp_dir/checkpoints/attempt-0001/checkpoint-270" \
  --output-dir outputs/training/EXP002_export_step270
```

双 3090 的 NCCL、BF16、ZeRO-3 两步更新、验证集评估和显存已有实机记录。双 5090 仍需运行预检和 Smoke，核对通信、显存、吞吐量和聚合模型的 CPU 重载。选用 Checkpoint 续训时，也需在目标服务器验证恢复流程。详见 [EXP002 研究记录](RESEARCH.md#exp002--完整-hos-action-sft-的-bf16-全参微调)。
