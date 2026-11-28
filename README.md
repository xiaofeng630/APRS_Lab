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

在同一台服务器用 1、2、4 或 8 张 GPU 从原始 Qwen3-VL-2B-Instruct 训练。视觉编码器、视觉连接层和语言模型全部参与训练。使用 BF16、无量化、AdamW、学习率 `1e-5`、3 Epoch、Gradient Checkpointing，两个 Seed 均为 42。数据、Prompt、模板、双图顺序、像素预算和 Cutoff 沿用 EXP001。Train/Val/Test 分别为 2,160、287、321 条，Test 留给后续评估。

入口只需启动一次，由它调用 torchrun。以下四条正式训练命令选择其中一条。默认策略为双卡 ZeRO-3，关闭 CPU Offload。单卡微批次默认 1，全局批次默认 8，梯度累积按 `全局批次 ÷ (GPU 数 × 单卡批次)` 计算并检查整除。用 `--gpus`、`--batch-size` 和 `--global-batch-size` 可调整。改变卡数时同步调整 `CUDA_VISIBLE_DEVICES`。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl

CUDA_VISIBLE_DEVICES=0 python -m training.train_full train --strategy single --gpus 1
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full train --strategy ddp --gpus 2
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full train --strategy zero2 --gpus 2
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full train --strategy zero3 --gpus 2
```

#### 服务器预检和 Smoke Test

```bash
# 仅检查配置、版本和编译工具，可在无 GPU 的环境运行
python -m training.train_full plan --strategy zero3 --gpus 2
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests

# 以下三条在双卡服务器运行
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full preflight --strategy zero3 --gpus 2
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full smoke --strategy zero3 --gpus 2
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full smoke --strategy zero3 --gpus 2 \
  --resume outputs/training/EXP002_qwen3vl2b_hos_full-smoke/zero3-2gpu/checkpoints/attempt-0001/checkpoint-1
```

`preflight` 检查每张卡的 CUDA、原生 BF16、空闲及总显存、NCCL all-reduce 和 DeepSpeed 导入及算子兼容信息。默认 Smoke 使用原始 Train、Val 各 16 条，执行两次优化器更新并保存两次 Checkpoint。它检查全局批次、前向 Loss、反向梯度范数和三类组件的 FP32 参数更新，记录逐卡 PyTorch 峰值显存及训练吞吐量，并在 CPU 重载导出的完整模型和 Processor 后执行一次前向。续训命令从第 1 步恢复并完成第 2 步。切换服务器验证策略时，给预检、试训和续训传相同的策略及卡数，并使用对应的试训子目录。试训报告位于 `outputs/training/EXP002_qwen3vl2b_hos_full-smoke/<策略>-<卡数>gpu/metrics/`。

本机离线环境中缺少 **`deepspeed` 和 `hjson`**。已发现 PyTorch 2.13.0（CUDA 13.0 构建）、NCCL 包 `nvidia-nccl-cu13` 2.29.7、Ninja 1.13.2、`einops`、`msgpack`、`py-cpuinfo` 和 `psutil`。本机未发现 `nvcc`。在服务器的环境中准备适配其 PyTorch、驱动和 CUDA 的 DeepSpeed 包及 `hjson`，然后用 `ds_report` 和预检确认。当前配置使用 PyTorch AdamW 且关闭 Offload，无需主动构建 DeepSpeed FusedAdam 或 CPUAdam。若服务器选用 FusedAdam 等 CUDA 扩展，可能需要现场 JIT 编译并准备匹配的 CUDA Toolkit、`nvcc`、C++ 编译器和 Ninja，或者预先携带按该环境构建的 wheel。 [DeepSpeed 依赖](https://github.com/deepspeedai/DeepSpeed/blob/master/requirements/requirements.txt) · [DeepSpeed 安装与算子构建](https://www.deepspeed.ai/tutorials/advanced-install/)

本地验证仅使用 CPU。服务器上要实际核对 NCCL 通信、各策略能否完成优化器更新、实际显存及吞吐量、DeepSpeed 分片的保存及恢复，以及汇聚后的模型重载。使用哪种策略运行正式训练，就先用该策略完成对应的 Smoke 和续训。

#### 正式 Checkpoint、续训和导出

```bash
exp_dir=outputs/training/EXP002_qwen3vl2b_hos_full
find "$exp_dir/checkpoints" -mindepth 2 -maxdepth 2 -type d -name 'checkpoint-*' | sort -V

# 双卡 ZeRO-3 示例，替换为最新的完整 Checkpoint
CUDA_VISIBLE_DEVICES=0,1 python -m training.train_full train --strategy zero3 --gpus 2 \
  --resume "$exp_dir/checkpoints/attempt-0001/checkpoint-270"

# 在另一个终端、从项目根目录查看首次训练日志
tail -n 100 -F outputs/training/EXP002_qwen3vl2b_hos_full/logs/attempt-0001.log

# 可选。在 CPU 上把指定 Checkpoint 已聚合的权重导出到一个新目录
CUDA_VISIBLE_DEVICES= python -m training.train_full export \
  --checkpoint "$exp_dir/checkpoints/attempt-0001/checkpoint-810" \
  --output-dir outputs/training/EXP002_export_step810
```

默认每个 Epoch 结束保存一次（270、540、810 步）。续训使用原卡数、策略、批量、数据、模型和依赖版本，再开一个 `attempt-*`，保留之前的 Checkpoint 和失败现场。统一日志在 `logs/attempt-*.log`，各 rank 的 stdout/stderr 在对应的 `attempt-*-ranks/`。配置、依赖及 GPU 记录、模型指纹、数据清单指纹和 Loss 曲线存于实验目录，`metrics/attempt-*/distributed.json` 提供逐卡峰值及吞吐量。正式运行的状态写入 `outputs/training/registry.json`。失败前已产生的分片和日志留在原处。

ZeRO-3 启用 Trainer 保存时的 16-bit 权重汇聚，所有 rank 参与保存。完整 Checkpoint 同时包含 DeepSpeed 分片训练状态和 Transformers 权重，需要为这两份数据预留磁盘。训练结束后，启动进程在 CPU 上重载完整模型和 Processor，并运行一次文本前向。验证通过后，标准 safetensors 和配套配置发布到 `outputs/training/EXP002_qwen3vl2b_hos_full/final_model/`，可用 `AutoModelForImageTextToText.from_pretrained` 和 `AutoProcessor.from_pretrained` 直接加载。上面的 CPU 导出命令适合单独取出某个 Epoch 的完整模型。 [Transformers 4.57 DeepSpeed 集成](https://huggingface.co/docs/transformers/v4.57.0/deepspeed)
