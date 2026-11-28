# 研究记录

## EXP001 · 完整 HOS Action-SFT 的 BF16 LoRA

- 基座为本地 Qwen3-VL-2B-Instruct。BF16 无量化，LoRA Rank/Alpha 均为 64，Dropout 0.05，仅训练语言模型的 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`。实测有 69,730,304 个可训练参数，占模型参数的 3.17%。视觉编码器和多模态连接层冻结，启用 Gradient Checkpointing。
- 3 Epoch，学习率 1e-4，AdamW、余弦调度、3% Warmup，训练和验证的单卡批大小均为 1，梯度累积 8，两个 Seed 均为 42。沿用 `aprs_qwen3_vl` 模板、65,536–737,280 像素预算和 2,048 Token 截止长度。
- 审计核对了 2,768 条样本的 5,536 个图片引用、RGB/EgoSphere 顺序、动作 JSON、场景划分及全部监督后缀。Train、Val、Test 分别为 2,160、287、321 条，序列长度分别为 1,445–1,474、1,445–1,471、1,445–1,475 Token，所有动作及结束 Token 完整保留。每条样本的 RGB 和 EgoSphere 分别展开为 660 和 512 个视觉 Token。
- 当前主机的 RTX 5060 Ti 16GB 完成了两步试训。训练 Loss 为 1.6951、0.9104，16 条试训验证样本的 Loss 为 0.7891。196 个 LoRA B 张量更新，PyTorch 峰值分配 7.87 GiB、峰值保留 10.68 GiB。保存的 392 个 LoRA 张量逐一通过重载比对，Processor 和 Tokenizer 同时通过重载检查。从第 1 步 Checkpoint 成功恢复并完成第 2 步。RTX 4060 Ti 16GB 尚无实测结果。试训及续训报告保存在本机 `reports/exp001/`。
- 旧完整 HOS LoRA 存档位于项目外 `../APRS_Lab_archive/APRS_SFT/runs/lora/`。适配器配置和训练参数记录为 BF16 LoRA、Rank 16、Alpha 32、Dropout 0、相同七类投影层、3 Epoch、学习率 1e-4、批大小 2、梯度累积 4、两个 Seed 42。最终 Adapter 和第 270、540、810 步 Checkpoint 均在存档中。

正式训练从 `prepared` 状态开始，注册表位于 `outputs/training/registry.json`。正式目录的 `config.yaml` 保存首次运行完整配置，`logs/attempt-*.yaml` 记录对应尝试所用配置，`metadata.json` 记录基座文件 SHA-256、依赖、Git 提交、GPU、时间和状态。数据来源、划分及清单 SHA-256 写入 `dataset_manifest.json`。首个尝试会创建 `evaluation/`，供后续评估使用。

每个 Epoch 的可恢复 Checkpoint 包含 Adapter、优化器、调度器、随机数和 Trainer 状态。续训使用同一基座、依赖、配置和数据清单，写入新尝试目录。在续训中查看完整 Loss 历史时，以 `metrics/attempt-*/trainer_state.json` 的 `log_history` 为准。训练完成后同目录还会生成 Loss 曲线和训练、验证汇总。每次尝试的耗时和显存写入 `resources.json`。失败现场和日志保留在原位置。如果第一次尝试在产生 Checkpoint 前失败，先将失败目录另行存档，再从头启动。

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
