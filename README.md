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
