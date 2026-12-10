# 研究记录

## EXP001 · 完整 HOS Action-SFT 的 BF16 LoRA

- 基座为本地 Qwen3-VL-2B-Instruct。BF16 无量化，LoRA Rank/Alpha 均为 64，Dropout 0.05，仅训练语言模型的 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`。实测有 69,730,304 个可训练参数，占模型参数的 3.17%。视觉编码器和多模态连接层冻结，启用 Gradient Checkpointing。
- 3 Epoch，学习率 1e-4，AdamW、余弦调度、3% Warmup，训练和验证的单卡批大小均为 1，梯度累积 8，两个 Seed 均为 42。沿用 `aprs_qwen3_vl` 模板、65,536–737,280 像素预算和 2,048 Token 截止长度。
- 审计核对了 2,768 条样本的 5,536 个图片引用、RGB/EgoSphere 顺序、动作 JSON、场景划分及全部监督后缀。Train、Val、Test 分别为 2,160、287、321 条，序列长度分别为 1,445–1,474、1,445–1,471、1,445–1,475 Token，所有动作及结束 Token 完整保留。每条样本的 RGB 和 EgoSphere 分别展开为 660 和 512 个视觉 Token。
- 当前主机的 RTX 5060 Ti 16GB 完成了两步试训。训练 Loss 为 1.6951、0.9104，16 条试训验证样本的 Loss 为 0.7891。196 个 LoRA B 张量更新，PyTorch 峰值分配 7.87 GiB、峰值保留 10.68 GiB。保存的 392 个 LoRA 张量逐一通过重载比对，Processor 和 Tokenizer 同时通过重载检查。从第 1 步 Checkpoint 成功恢复并完成第 2 步。RTX 4060 Ti 16GB 尚无实测结果。试训及续训报告保存在本机 `reports/exp001/`。
- 旧完整 HOS LoRA 存档位于项目外 `../APRS_Lab_archive/APRS_SFT/runs/lora/`。适配器配置和训练参数记录为 BF16 LoRA、Rank 16、Alpha 32、Dropout 0、相同七类投影层、3 Epoch、学习率 1e-4、批大小 2、梯度累积 4、两个 Seed 42。最终 Adapter 和第 270、540、810 步 Checkpoint 均在存档中。

正式训练从 `prepared` 状态开始，注册表位于 `outputs/training/registry.json`。正式目录的 `config.yaml` 保存首次运行完整配置，`logs/attempt-*.yaml` 记录对应尝试所用配置，`metadata.json` 记录基座文件 SHA-256、依赖、Git 提交、GPU、时间和状态。数据来源、划分及清单 SHA-256 写入 `dataset_manifest.json`。首个尝试会创建 `evaluation/`，供后续评估使用。

每个 Epoch 的可恢复 Checkpoint 包含 Adapter、优化器、调度器、随机数和 Trainer 状态。续训使用同一基座、依赖、配置和数据清单，写入新尝试目录。在续训中查看完整 Loss 历史时，以 `metrics/attempt-*/trainer_state.json` 的 `log_history` 为准。训练完成后同目录还会生成 Loss 曲线和训练、验证汇总。每次尝试的耗时和显存写入 `resources.json`。失败现场和日志保留在原位置。如果第一次尝试在产生 Checkpoint 前失败，先将失败目录另行存档，再从头启动。

## EXP003 · Qwen3-VL-4B-Instruct BF16 LoRA

- 沿用 EXP001 的 HOS 数据、Prompt、图像预算和优化参数。冻结 Vision Encoder 和 Projector，仅训练语言模型七类投影的 LoRA 权重。基座为未量化 BF16，LoRA 可训练参数沿用 LLaMA-Factory 的 FP32 存储。
- Rank 16、32、64 的可训练参数分别为 33,030,144、66,060,288、132,120,576，占总参数的 0.739%、1.467%、2.891%。Rank 64、Alpha 64 已在 RTX 5060 Ti 16 GB 上通过两步试训和 Adapter 重载校验，Eval Loss 为 0.4054，PyTorch 峰值 allocated 13.22 GiB、reserved 14.49 GiB。
- 完整数据审计覆盖 Train、Val、Test 的 2,160、287、321 条样本，三组最大长度分别为 1,474、1,471、1,475 Tokens。每条样本的 RGB 和 EgoSphere 分别为 660 和 512 个视觉 Tokens，均未截断。训练集最长序列按 8 对齐后为 1,480 Tokens，比 Rank 64 试训最大对齐长度多 8 个，正式训练的显存峰值待实测。
- 正式配置默认 Rank 64、Alpha 64，每 90 个优化器步验证一次，第 270、540、810 步各保留可续训的 Adapter Checkpoint。命令见 [EXP003 运行说明](README.md#exp003-4b-bf16-lora-可行性验证)。

## EXP006 / EXP007 · HOS 双 FOV BF16 LoRA

两组共享 Qwen3-VL-4B-Instruct 基座及其文件 SHA-256，训练配置仅模型、数据和输出路径不同。两套数据使用相同划分和动作标签，Train、Val、Test 分别为 1,600、201、231 步，图像由各自 FOV 渲染。训练均为 3 Epoch、600 个优化器步、132,120,576 个可训练参数。LoRA Rank/Alpha 64、Dropout 0.05，单卡 batch 1、累积 8、有效 batch 8，AdamW、学习率 1e-4、余弦调度、3% warmup、seed 42。沿用 `aprs_qwen3_vl` 模板、65,536–737,280 像素预算和 2,048 Token 上限。

- EXP006 小 FOV 使用 RTX 5060 Ti 和 PyTorch 2.13.0。Train Loss 0.15214，三轮 Eval Loss 为 0.16899、0.16336、0.18242。Trainer 耗时 9,561.8 秒，总运行 9,768.0 秒，PyTorch 峰值分配 13.31 GiB、保留 14.23 GiB。
- EXP007 大 FOV 使用算家云 RTX 4090 D 和 PyTorch 2.8.0。Train Loss 0.12805，三轮 Eval Loss 为 0.16281、0.13620、0.13741。Trainer 耗时 4,351.6 秒，总运行 4,555.5 秒，峰值分配 13.61 GiB、保留 16.85 GiB。回传包含最终 Adapter、日志、曲线和实验记录。

两个最终 Adapter 的张量总量及有限性已核对。两组记录中的 LLaMA-Factory 0.9.5、Transformers 4.57.6、Accelerate 1.11.0、PEFT 0.18.1、Datasets 4.0.0 和 bitsandbytes 0.50.2 一致。两组验证 loss 来自各自的 FOV 输入。跨 FOV 表现使用固定的六组单步预测和配对样本衡量。

2026-12-10 在 RTX 5060 Ti 上使用单一 vLLM 0.29.0 BF16 服务注册两个 Adapter。六组各先快测 3 条，再串行评测两套 Test 各 231 条，共 1,386 次正式预测。请求沿用双图模板、训练图像预算、温度 0、top-p 1、最大生成 64 tokens。每个 FOV 在三模型之间使用相同图像字节和顺序。

- 大 FOV 的动作类型准确率在 Base、EXP006、EXP007 上依次为 61.04%、74.89%、86.15%，STOP F1 为 53.59%、62.82%、79.22%。
- 小 FOV 的准确率依次为 78.79%、90.91%、90.04%，STOP F1 为 76.30%、87.43%、82.96%。
- 六组共同正确预测为 MOVE 的 81 条样本上，Base 的 yaw/pitch MAE 在大、小 FOV 上分别为 87.43°/6.70° 和 87.46°/6.54°。EXP006 分别为 66.37°/4.21° 和 69.25°/4.15°，EXP007 分别为 64.88°/2.30° 和 68.57°/4.09°。
- 按模型分别在大小 FOV 之间配对，共同正确 MOVE 为 Base 89 条、EXP006 118 条、EXP007 138 条。小 FOV 减大 FOV 的 yaw/pitch MAE 差值依次为 +0.02°/−0.15°、+6.00°/−0.29°、+9.63°/+2.36°。各组完整分母、预测日志、逐样本配对和图表位于本地 `outputs/evaluation/hos-fov/run.uEvCofKf/`。

## EXP002 · 完整 HOS Action-SFT 的 BF16 全参微调

- Qwen3-VL-2B-Instruct 的视觉编码器、视觉连接层和语言模型全部训练。使用 BF16、SDPA、梯度检查点、学习率 `1e-5`、余弦调度和 3% Warmup。默认双卡 ZeRO-3，每卡批次 1、全局批次 8、梯度累积 4。默认 3 Epoch 共 810 次更新，6 Epoch 共 1,620 次。数据、Prompt、模板、双图顺序、像素范围及 2,048 Token 截止长度沿用 EXP001。
- 双 RTX 3090 24 GB 已通过双卡 NCCL All-Reduce、原生 BF16 和 ZeRO-3 试训。实测环境为 Python 3.13.5、PyTorch 2.8.0+cu128、TorchVision 0.23.0+cu128、TorchAudio 2.8.0+cu128、CUDA Toolkit 12.8、NCCL 2.27.3、DeepSpeed 0.20.1、Transformers 4.57.6、Accelerate 1.11.0 和 LLaMA-Factory 0.9.5。DeepSpeed 0.20.1 缺少兼容算子诊断字段，改为可选读取后预检通过。TorchAudio 换成相同 CUDA 构建后，LLaMA-Factory 导入恢复。
- 双 3090 的 `adamw_torch` 在首个更新因 foreach 临时分配额外约 3.73 GiB 而 OOM。改用 PyTorch 原生 `adamw_torch_fused` 和 `expandable_segments:True` 后，两次优化器更新和验证集评估成功。每卡 PyTorch 峰值 allocated 约 21.52 GiB、reserved 约 23.19 GiB。Train、Val、Test 分别为 2,160、287、321 条，路径映射后 5,536 个图像引用全部有效。
- 实测单个完整 DeepSpeed Checkpoint 约 28 GB，推理用 BF16 模型约 4 GB。正式训练默认每 Epoch 评估，训练期间关闭 Checkpoint。Smoke 默认两次更新、一次验证。最终由 Trainer 保存聚合权重，经 CPU 重载和前向验证后发布至 `final_model/`。完整 Checkpoint 和恢复为可选流程。
- 本地 CPU 验证覆盖配置、保存策略、模拟运行及续训、模型分片重载和前向。双 RTX 5090 32 GB 仍需验证驱动和 CUDA 架构、NCCL、ZeRO-3 两步更新、实际显存和吞吐量、最终模型导出及选用的 Checkpoint 恢复流程。服务器命令见 [EXP002 部署说明](README.md#exp002-完整-hos-全参微调)。

## 已完成

- 海康 HM-TD5537T-7/W 可见光 RGB 和 PTZ 接入已用于闭环采集。投影将局部图像及有效区转换为 ERP，EgoSphere 累计覆盖和历史动作，训练格式以首帧水平角为中心。来源为 APRS_1 原有相机、投影和 EgoSphere 文档及迁移的逐步实机记录。
- HOS ShareGPT 数据划分按场景隔离。历史划分报告记录 216 个场景、969 条轨迹和 2,768 条单步观测，训练、验证、测试分别为 2,160、287、321 条。历史检查中 RGB、EgoSphere 和可用全景的跨集合精确像素重复数均为 0。266 条轨迹的源元数据没有全景路径。
- qwen4-max 的 aprs-spatial-v3 教师生成已完成 200 个选定样本。对应 Action-only 和 Spatial Reasoning 保留相同的样本 ID 和专家动作，共 129 Move、71 Stop。正式尝试日志包含 200 次完成和 1 次中断。分析长度为 121–171 个 Qwen3-VL-2B-Instruct Token，中位数 139.5。来源为正式生成目录的 statistics.json 和尝试日志。
- BF16 LoRA 与 NF4 QLoRA 均有存档的两步试训报告。BF16 试训历史验证 loss 为 1.1488，196 个 LoRA B 张量发生了更新。旧 BF16 全量训练存档记录跑完 3 Epoch，训练 loss 0.1443、验证 loss 0.1836。两组 200 样本的 BF16 LoRA 记录均为 5 Epoch。来源为 reports/ 和旧训练结果归档。

## 已观察到的现象和证据范围

- 固定种子抽取的 24 条验证样本上，BF16 基座动作合法率 100%，Move/Stop 准确率 62.5%，严格动作匹配率 4.2%。来源为 reports/lora/baseline_metrics.json。
- 旧 runs/diagnosis/summary.json 记录的 287 条验证样本上，BF16 基座与第 810 步适配器的严格动作匹配率分别为 5.2% 和 42.5%。适配器有效 Move 中有 111/190 为 180° 掉头，全量训练集的专家 Move 为 270/1,393。前者是验证集上的预测，后者是训练标签。离线输入来自专家轨迹，实机连续动作会改变下一步看到的图和记忆。
- Spatial-200 的一份实机存档记录了 8 个搜索步骤、7 次执行动作、4 次重访，最后覆盖 9.82%，运行因中断终止。来源为 datasets/spatial_sft/provenance/search_trajectories/current_actor_sft_live/20261128T024828_640265Z/summary.json。现有记录不足以比较两组 200 样本模型的闭环成功率。

## 下一阶段

1. 在相同场景、初始位姿和解码条件下比较两种监督的单步角误差、停止质量、实机成功率、重访率及累计覆盖。
2. 检查半圈动作在不同初始朝向和覆盖阶段的分布，使用连续轨迹辨别标签频率、后端格式和历史图分布对反复掉头的影响。
3. 按固定场景切分检查教师空间描述的图像依据，以及描述和专家动作的一致性，再决定是否扩展正式教师样本。

历史章节中的实验数字来自迁移前记录。
