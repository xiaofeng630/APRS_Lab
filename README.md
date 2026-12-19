# APRS_Lab

主动视觉搜索研究项目。相机采集当前 RGB 和 PTZ 位姿，空间记忆将历史视野投影到 EgoSphere。VLM 以当前 RGB、EgoSphere 和目标描述为输入，返回相对转动或停止动作。项目同时提供 HOS 数据构建、教师空间监督生成，以及基于 LLaMA-Factory 的 Qwen3-VL-2B-Instruct 微调。

## 目录

```text
APRS_Lab/
├── camera/hikvision.py         海康 HCNetSDK、PTZ、FOV、稳定 RGB 帧
├── memory/                    ERP 投影、EgoSphere 融合及覆盖
├── models/                    VLM 客户端、双图推理、动作校验
├── evaluation/                HOS 离线评估、实机闭环和结果对比
├── data_builder/              HOS 转换、正式教师生成及续传
├── training/                  BF16、NF4 独立入口和共享 Qwen 模板
├── configs/                   训练配置及数据路径
├── datasets/
│   ├── raw/hos-sft/           HOS 原始局部图、全景及标注
│   ├── action_sft/            完整动作划分、EgoSphere 及 Action-200 恢复索引
│   └── spatial_sft/           Spatial-200、样本清单及教师生成记录
├── outputs/
│   ├── training/              本机训练产物及正式实验注册表
│   ├── evaluation/            按模型与运行保存的评估结果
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

## 模型评估

### 部署 base 或 EXP001

在单独的 vLLM 环境中从项目根目录执行。下面两条启动命令使用同一个端口，可按需择一运行。第二条同时提供基座和 EXP001，使用 Rank 64 的最终适配器。评估进程使用 `qwen_vl` 环境和已启动的服务。部署时为各模型使用同一个 `aprs_qwen3_vl` 模板、BF16 和 vLLM 解码默认配置，保留 Qwen3-VL 权重配套的图像处理器设置。客户端已按训练配置预缩放 RGB 和 EgoSphere，服务端负责视觉 Patch 对齐。使用独立的推理设备或服务环境，避免占用 EXP002 训练所用显卡。 [vLLM 服务参数](https://docs.vllm.ai/en/stable/cli/serve/) · [vLLM LoRA 部署文档](https://docs.vllm.ai/en/stable/features/lora/)

```bash
base_model=${APRS_MODEL_PATH:-/home/xiaofeng/models/Qwen3-VL-2B-Instruct}
adapter="$PWD/outputs/training/EXP001_qwen3vl2b_hos_lora_r64/final_adapter"
template="$PWD/evaluation/aprs_qwen3_vl.jinja"

# 只提供基座
vllm serve "$base_model" --host 127.0.0.1 --port 9001 \
  --served-model-name Qwen3-VL-2B-Instruct --dtype bfloat16 --max-model-len 2048 \
  --chat-template "$template" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --generation-config vllm

# 同时提供基座和 EXP001
vllm serve "$base_model" --host 127.0.0.1 --port 9001 \
  --served-model-name Qwen3-VL-2B-Instruct --dtype bfloat16 --max-model-len 2048 \
  --chat-template "$template" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --generation-config vllm \
  --enable-lora --max-lora-rank 64 --lora-modules "aprs-exp001=$adapter"
```

EXP002 完成后可用其 `final_model/` 替换基座启动命令的权重路径，并将服务名设为 `aprs-exp002`。自定义动作模型用 `--model <标识> --served-model <服务名>`，预设也可覆盖 `--served-model`。评估先检查 `/models`，逐条核对响应的模型 ID。服务别名与实际权重的对应关系由部署方提供，可用 `--model-revision` 记录权重版本或校验值。指定其他端点用 `--base-url <地址>/v1`。本地模式使用回环地址，远程模式用 `--backend remote` 和 HTTPS。API 密钥可通过 `APRS_EVAL_API_KEY` 设置。

### 自采数据闭环评测

服务在第一个终端启动。以下命令用 `qwen_vl` 的 vLLM，`env -u PYTHONPATH` 避免载入训练用的 Transformers 覆盖层。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
base=/home/xiaofeng/models/Qwen3-VL-4B-Instruct
adapter="$PWD/outputs/training/EXP004_qwen3vl4b_dog_lora/final_adapter"
env -u PYTHONPATH HF_HUB_OFFLINE=1 vllm serve "$base" \
  --host 127.0.0.1 --port 9002 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype bfloat16 --max-model-len 2048 --enforce-eager \
  --gpu-memory-utilization 0.82 --max-num-seqs 1 \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --generation-config vllm \
  --enable-lora --max-lora-rank 16 --lora-modules "aprs-exp004=$adapter"
```

在第二个终端从仓库根目录运行：

```bash
conda activate qwen_vl
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python -m evaluation.dog_rollout
```

默认排除 `dog_train` 样本以及训练用全景的其他目标，评测其余已构建目标。每个目标按已有初始 PT 启动，
最多执行 10 步。模型预测 STOP 时停止，当时目标可见率达到 80% 才算有效 STOP。
正式评测使用原始 EgoSphere，并从 `dog_train.jsonl` 读取微调时的 System Prompt。`manifest.json` 记录提示词原文及指纹。
打开 `outputs/evaluation/exp004/nontrain/index.html` 可逐步查看 RGB、EgoSphere、动作与姿态。
同目录同配置重跑会跳过已完成轨迹。使用 `--prompt-mode plain-ego` 可对照去除叠加说明的提示词，
默认输出到独立的 `nontrain-plain-ego` 目录。
用 `--sample sample_000101 --output <新目录>` 可试跑单个目标。
要用同一起点对照基座，可在新的输出目录中通过 `--models exp004 base4b` 运行两个模型。

### HOS 双 FOV 试样

从官方 `hos_sft_panorama/<scene>/sft.json` 读取目标描述、逐步朝向和原始动作，直接从同场景全景图渲染。固定试样为 `hos_100_0`、`hos_156_0`、`hos_29_0`、`hos_86_0` 和 `hos_24_3`，覆盖半圈转动、上下俯仰、回访和初始视角直接 STOP。

```bash
conda activate qwen_vl
python -m data_builder.hos_fov_pilot
```

默认在 `/home/xiaofeng/datasets` 下新建 `HOS_SFT_LargeFOV`、`HOS_SFT_SmallFOV` 和 `HOS_SFT_FOV_Pilot_Review`。可用 `--output-parent` 指定另一个已存在的父目录。两组共用同一份 20 条 ShareGPT 试样清单和动作标签，图像路径相对于各自数据集目录。审核目录的 `index.html` 并排显示两种 RGB 和 EgoSphere，`pilot_report.json` 保存官方动作、原始推理、姿态和逐步验证。样本沿用官方 SFT 发布的 `train` 标记，报告中的 `prior_project_split` 表示本地历史划分。

大 FOV 采用官方渲染器的 100° HFOV，并按官方 SFT 裁图的 960×720 画幅得到 83.581657° VFOV。小 FOV 使用实机的 52.76° HFOV、31.18° VFOV，按针孔模型选取 960×540 栅格。两组 EgoSphere 都采用 Dog v2 的 1920×960、初始 yaw 居中、30° 网格、历史箭头和当前准星。未观测的底图像素为黑色，叠加层可以跨过空白。试样中的 STOP 沿用原始提交姿态，目标可见率需要独立目标位置或框标注。

### HOS 双 FOV 完整数据

```bash
conda activate qwen_vl
python -m data_builder.hos_fov
```

正式数据沿用试样几何和叠加配置。构建器遍历官方轨迹，优先复用现有 HOS 场景划分，否则按解码后相同的全景图分组，用种子 42 做 80%/10%/10% 划分。完成配对验证后发布到上述两个数据集目录，原试样和对照图会归档到同级的 `HOS_SFT_FOV_Pilot_Archive`。需要重新生成时，使用 `--output-parent` 指向另一个已存在的父目录。

每套包含 `hos_{train,val,test}.jsonl`、`dataset_info.json`、对应的 `trajectories/{train,val,test}.jsonl`、`rejected_trajectories.jsonl` 和 `statistics.json`。轨迹元数据保留原始全景图路径及哈希、目标描述、初始和逐步姿态、官方动作及原始推理。训练清单只监督 MOVE 和 STOP 的 JSON 动作。超出最短角度范围的官方环形 yaw 转动编码成到达同一记录姿态的最短等价角，原始动作仍记录在元数据中。覆盖率基于叠加前的有效像素掩码，报告包含逐步均值和各轨迹末步均值。

### EXP006 / EXP007 双 FOV 4B BF16 LoRA

EXP006 使用小 FOV，EXP007 使用大 FOV。两项继承 EXP003 的未量化 Qwen3-VL-4B-Instruct、Rank 64、Alpha 64、Dropout 0.05、Cutoff 2048、图像预算和优化器。单卡训练和验证批大小均为 1，梯度累积 8，有效训练批大小 8。启用非重入梯度检查点，冻结视觉塔和投影器。两项都训练 3 轮，每轮 200 个优化器步，按轮验证 loss 并保存可续训 Checkpoint。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
source /home/xiaofeng/miniconda3/etc/profile.d/conda.sh
conda activate qwen_vl
env -u PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  python -m training.train_lora train --config hos_small_fov_lora
```

大 FOV 使用 `--config hos_large_fov_lora`。云服务器目录不同时，可用 `APRS_HOS_FOV_MODEL_PATH` 指定模型目录，用 `APRS_HOS_FOV_DATASET_ROOT` 指定两个正式 FOV 数据集的父目录。保持单卡、批大小 1 和梯度累积 8 可维持相同的有效批大小。训练前可用 `python -m training.audit --config hos_small_fov_lora` 或对应的大 FOV 配置验证双图样本与动作标签。

各实验独立保存到 `outputs/training/EXP006_qwen3vl4b_hos_small_fov_lora_r64` 或 `outputs/training/EXP007_qwen3vl4b_hos_large_fov_lora_r64`。完整日志、配置快照、数据指纹、每轮 Checkpoint、训练和验证曲线、验证 loss 汇总及最终 Adapter 均由正式入口保存。

### HOS 双 FOV 单步交叉评测

在 `qwen_vl` 环境中用 vLLM 启动 Qwen3-VL-4B-Instruct 的 BF16 服务，注册 `aprs-exp006` 和 `aprs-exp007`，设置 `--max-lora-rank 64`、`--max-model-len 2048`、`--max-num-seqs 1`、`--generation-config vllm`，并载入 `evaluation/aprs_qwen3_vl.jinja`。两个 Adapter 都可在单一服务注册，每次单步请求只选用一个模型。六组固定使用温度 0、top-p 1 和最多 64 个生成 token。

```bash
python -m evaluation.hos_fov --output-parent outputs/evaluation/hos-fov \
  --base-url http://127.0.0.1:9016/v1 --revisions /path/to/revisions.json
python -m evaluation.hos_fov_report /path/to/suite
```

`revisions.json` 记录 `base4b`、`exp006` 和 `exp007` 对应的模型指纹。批量评测先跑六组各 3 条的快测，随后读取各 FOV 的完整 Test。续跑时用 `--resume /path/to/suite` 替换 `--output-parent`，并沿用同一服务地址、指纹文件和数据目录。汇总包含每组指标、按 `sample_id` 匹配的逐样本预测及角度误差，以及多组共同正确预测为 MOVE 的 MAE。

### HOS 双 FOV 闭环搜索

使用现有 HOS SFT Test 划分的 78 条完整任务和 18 张原始全景。两组共享任务描述、全景和初始姿态。EXP006 使用 52.76° × 31.18°，EXP007 使用 100° × 83.58°。每次 MOVE 都在原始全景上用模型预测的相对 yaw / pitch 投影下一帧，EgoSphere 以初始 yaw 为中心，使用已观察的画面、30° 网格、历史轨迹和当前准星。模型只接收当前 RGB、EgoSphere 和目标描述。默认最多 10 次决策，可用 `--max-steps` 修改。

**部署。** 在仓库根目录执行，沿用单步交叉评测的服务参数和模板。

```bash
conda activate qwen_vl
base=/home/xiaofeng/models/Qwen3-VL-4B-Instruct
train="$PWD/outputs/training"
env -u PYTHONPATH HF_HUB_OFFLINE=1 vllm serve "$base" \
  --host 127.0.0.1 --port 9016 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype bfloat16 --seed 42 --max-model-len 2048 --enforce-eager \
  --gpu-memory-utilization 0.82 --max-num-seqs 1 --generation-config vllm \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --enable-lora --max-lora-rank 64 \
  --lora-modules "aprs-exp006=$train/EXP006_qwen3vl4b_hos_small_fov_lora_r64/final_adapter" \
                 "aprs-exp007=$train/EXP007_qwen3vl4b_hos_large_fov_lora_r64/final_adapter"
```

**两条任务试跑。** 按任务 ID 排序后使用随机种子 42 抽样。模型请求沿用训练 System Prompt、图像预缩放预算、温度 0、top-p 1 和最大 64 输出 token。使用对应部署权重的单步评测指纹文件。

```bash
conda activate qwen_vl
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
revisions=outputs/evaluation/hos-fov/run.uEvCofKf/revisions.json
python -m evaluation.hos_rollout --output outputs/evaluation/hos-rollout/pilot \
  --revisions "$revisions" --limit 2 --max-steps 10
python -m http.server 8766 --bind 127.0.0.1 --directory outputs/evaluation/hos-rollout
```

打开 [试跑回放](http://127.0.0.1:8766/pilot/)。首页显示配对指标和任务列表，回放按同一决策编号并排显示两组的输入、姿态、原始输出和执行结果，可直接打开最终 STOP 的 RGB。

**目标补标与计分。** 官方 SFT 原始全景导出的 `sft.json` 包含任务描述、输入朝向、推理内容和动作。普通版和高清版 Benchmark 的 457 个标注文件相同，目标角度区间对应各自的 Benchmark 任务。核对 Benchmark 与 RL 发布文件后，本 Test 划分未找到可按全景和描述可靠对应的独立目标框。试跑的两个框是在原始全景上补画的，分别对应蓝色药剂师标牌和冷柜上方摆放卫生纸的一层货架。 [官方 SFT 全景](https://huggingface.co/datasets/humanoid-vstar/hos_sft_panorama) · [官方 HOS Benchmark](https://huggingface.co/datasets/humanoid-vstar/hstar_bench) · [高清版](https://huggingface.co/datasets/humanoid-vstar/hstar_bench_png) · [官方 RL 训练集](https://huggingface.co/datasets/humanoid-vstar/hvs_rl)

在网页展开「原始全景与目标补标」，拖画目标框后导出 `targets.json` 并保存到该次评测目录。跨接缝目标可勾选「跨接缝」并拖画中间的补集。标注按任务 ID 和全景 SHA-256 绑定，`box` 使用归一化的 `[x, y, width, height]`，横向允许跨接缝。已有同坐标系的可靠目标框可使用相同格式导入。补标后可直接用保存的轨迹重算：

```bash
python -m evaluation.hos_rollout --output outputs/evaluation/hos-rollout/pilot --review-only
```

SR 以全部计划任务为分母，要求模型执行 STOP 时目标框的 ERP 可见率至少为 80%。TDR 同样以全部计划任务为分母，统计任一已渲染画面达到该阈值的任务，包括初始帧及最后一次 MOVE 后的帧。达到步数上限时，即使最后一帧达标也只计入 TDR。网页同时报告逐帧完整入框和该 FOV 是否存在可完整容纳目标框的朝向。缺少目标框的任务待判定，SR 和 TDR 在每组所有任务都评分后发布。错误 STOP 比例以实际 STOP 次数为分母。搜索步数含 STOP 决策。重复探索率按 MOVE 后各视野与此前累计视野重叠的 ERP 像素数除以这些视野的像素总数。推理耗时为单任务全部模型请求的耗时之和。

搜索完成率 CR 统计以 `model_stop` 终止且决策步数少于 10 的任务，占全部计划任务的比例。第 10 步 STOP、达到步数上限、无效动作和推理异常均计为未完成。CR 无需目标框。使用 `--review-only` 可从已有轨迹更新 CR、配对完成结果、终止原因及步数分布。

**正式评测。** 在仓库根目录的评测终端手动执行。首次评测和续跑用同一条命令：

```bash
python -m evaluation.hos_rollout --output outputs/evaluation/hos-rollout/test78 \
  --revisions "$revisions" --max-steps 10
```

同目录按模型和任务跳过已完成轨迹，服务错误或中断的任务可重跑。正式回放在 [test78](http://127.0.0.1:8766/test78/)。如需迁移试跑标注，可将试跑目录的 `targets.json` 复制为正式目录的 `targets.json`，或通过 `--annotations` 传入外部标注文件，再执行 `--review-only`。

### HOS 双 FOV 分歧案例审核

在仓库根目录用已保存的闭环结果生成审核页。该命令离线读取两组轨迹，按 CR 筛出仅小 FOV 完成和仅大 FOV 完成的任务，并从原始全景为双方轨迹中出现过的朝向重新投影两种 FOV 的 RGB。

```bash
conda activate qwen_vl
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python -m evaluation.hos_case_analysis --source outputs/evaluation/hos-rollout/test78
python -m http.server 8766 --bind 127.0.0.1 --directory outputs/evaluation/hos-rollout
```

打开 [分歧案例审核页](http://127.0.0.1:8766/test78-cases/)。页面默认选中完成方的最后一个朝向，也可选两条轨迹的任一画面，或从当前回放直接取朝向。原始 RGB、EgoSphere 和全景继续从 `test78` 读取，因此静态服务需从两目录的共同父目录启动。使用任务链接可直接打开个案，例如 [hos_8_2](http://127.0.0.1:8766/test78-cases/?task=hos_8_2)。

在原始全景上画目标框，可多选原因并填写备注。编辑自动保存到当前浏览器。确认目标框后可标为已审核，其他任务继续显示待人工审核。原因汇总计入已保存的人工标记，含草稿。可导出 `hos-case-reviews.json` 备份，并在同一批轨迹的审核页重新导入。轨迹统计中的重访指某个后续画面的循环 yaw 差和 pitch 差均不超过 5°，曾出现相近朝向即计一次。

### HOS 离线评估

```bash
conda activate qwen_vl
python -m evaluation.offline --model base --limit 3
python -m evaluation.offline --model base
python -m evaluation.offline --model exp001
python -m evaluation.compare --models base exp001
```

默认使用注册表的 321 条 Test，`--split val` 使用 287 条 Val。`--limit N` 取清单开头的 N 条作为快测。输入使用原清单的位姿、RGB、EgoSphere 和指令。输出到 `outputs/evaluation/<模型>/offline/<运行 ID>/`，包含 `predictions.jsonl` 和 `summary.json`。逐条记录专家动作、模型原始响应、动作、请求耗时及错误。摘要记录清单 SHA-256、实际输入图片的有序指纹、模板、解码参数和各指标的分子与分母。

- JSON 合法率是正常结束且符合严格动作 JSON 契约的回复数除以已处理样本数。通过位姿校验的可执行动作另计可执行率。
- 动作类型准确率以全部已处理样本为分母。无可执行动作计错。Yaw 和 Pitch MAE 只在专家与可执行预测均为 Move 的样本上计算。Yaw 取环绕后的最短角差，Pitch 取绝对角差。
- Stop Precision 的分母是可执行预测中的 Stop，Stop Recall 的分母是专家标注中的全部 Stop。两者的分子均为正确预测的 Stop。
- 平均推理耗时从发起 HTTP 请求计至收到响应或请求失败，包含计时的失败请求。零分母显示为空。响应模型不匹配或输入读取失败会保留已处理记录，并把整次运行标为失败。

### EXP002 推理一致性诊断

在项目根目录执行。诊断固定 Train、Test 各 10 条，每个 split 含 5 条专家 Move、5 条专家 Stop，优先覆盖不同场景。历史预测文件可选，按样本 ID、清单 SHA-256 和图像 SHA-256 对齐。每次诊断用新目录。如果部署没有使用这里的默认模型路径，请修改 `exp002`。

```bash
conda activate qwen_vl
exp002="$PWD/outputs/training/EXP002_qwen3vl2b_hos_full"
diag="$PWD/outputs/evaluation/exp002/diagnosis/$(date +%Y%m%d-%H%M%S)"
python -m evaluation.diagnose_exp002 prepare --directory "$diag" \
  --historical "$PWD"/outputs/evaluation/exp002/offline/*/predictions.jsonl

# 停止 vLLM 后运行。CPU 模式可加 --device cpu --dtype float32 --threads 8。
python -m evaluation.diagnose_exp002 transformers --directory "$diag" \
  --model-path "$exp002/final_model" --training-config "$exp002/logs/attempt-0001.yaml" \
  --base-model "${APRS_MODEL_PATH:-/home/xiaofeng/models/Qwen3-VL-2B-Instruct}" --fingerprint
```

无历史评估时省略 `--historical`。训练快照的适配模型路径由 `--model-path` 覆盖，保留模板、像素预算、Cutoff 和监督掩码。`--inputs-only` 可只检查输入和模型文件，跳过加载权重和前向。Teacher-forcing Loss 是专家回复及结束标记的平均 token 交叉熵。Move、Stop 概率来自共同的 JSON 前缀后的同一位置，使用全词表 softmax。模型输出用贪婪解码。

```bash
# 等 Transformers 进程退出后，在前台启动 vLLM。
vllm serve "$exp002/final_model" --host 127.0.0.1 --port 9001 \
  --served-model-name aprs-exp002 --dtype bfloat16 --max-model-len 2048 \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --generation-config vllm
```

在另一终端从项目根目录执行，`diag` 设为上面创建的同一路径。若 vLLM 版本不支持 `return_token_ids`，可以省略该参数，用原始回复和 prompt token 数比较。

```bash
python -m evaluation.diagnose_exp002 vllm --directory "$diag" --model exp002 --return-token-ids
python -m evaluation.diagnose_exp002 compare --directory "$diag"
```

`dataset.json` 给出各划分的动作比例及角度频数。`transformers.jsonl` 保存逐条 Prompt、视觉 Token、原始回复、Loss 和动作概率。`comparison.json` 按样本并排记录专家动作、Transformers、新 vLLM 和匹配的历史 vLLM 回复。相同的 Prompt token 数只说明长度一致，可用 `return_token_ids` 核对实际序列。

### 实机评估

设置 `HIK_CAMERA_HOST`、`HIK_CAMERA_USER`、`HIK_CAMERA_PASSWORD`。按相机环境设置 `HIK_SDK_DIR`，并将可见光相机置于 1×。省略 `--initial-pt` 时由当前稳定姿态起步。`--scene` 应标识同一台相机下的同一场景和目标布置。

```bash
python -m evaluation.live --model base --target "寻找矿泉水瓶" \
  --scene lab-bottle-01 --initial-pt 0 0 --max-steps 20
python -m evaluation.live --model exp001 --target "寻找矿泉水瓶" \
  --scene lab-bottle-01 --initial-pt 0 0 --max-steps 20
python -m evaluation.compare --mode live --models base exp001
```

每轮读取稳定 RGB 和实际 PTZ，更新以首帧 yaw 为中心的 EgoSphere，执行校验通过的连续双轴 PT。每步保存 RGB、EgoSphere、位姿、响应和动作。达到搜索步数上限且最后一步为 Move 时，额外保留移动后的最终观测。累计转动取成功到位前后的最短 yaw 差绝对值与 pitch 差绝对值，并分别汇报两轴。重访指与任一之前观测的两轴角差均不超过 `--revisit-deg`，默认 2°。实机摘要保存最终覆盖率、结束原因、模型是否 Stop 和独立的人工结果。在交互终端查看最终 RGB 后输入 `y` 或 `n`，回车或 `--no-confirm` 留空。

对比默认读取每个模型在所选模式下的最新运行，也可用 `--run-ids` 按模型顺序选定历史运行。仅接受完成的运行。离线要求划分、样本、图片指纹和评估设置一致。实机还要求场景、目标、相机、初始实际 PTZ、FOV 及分辨率等设置一致。对比只读结果，在 `outputs/evaluation/comparisons/<运行 ID>/` 写入 CSV 和带源运行记录的 JSON。

## 数据构建

```bash
python -m data_builder.prepare --help
python -m data_builder.spatial --help
python -m data_builder.spatial generate --help
```

`data_builder.prepare` 从 `datasets/action_sft/sft_dataset/` 的轨迹构建场景隔离的 ShareGPT 清单，默认输出到空的 `outputs/prepare/`。可用 `--source` 指定另一份已转换的轨迹。

`data_builder.spatial` 通过 `prepare` 固定初始样本和输入指纹，`generate` 调用教师或接续未完成样本，`extend` 扩展累计目标，`replace-failed` 留痕替换已达到失败上限的样本。默认使用 `datasets/spatial_sft/` 中的 v3 正式记录。新一轮独立生成可通过 `--dataset-dir` 指定新目录。使用远程教师时，配置 HTTPS 地址和 `DASHSCOPE_API_KEY`，也可在 `generate` 子命令传入 `--api-config`。续传校验来源清单、Prompt 哈希、输入图片和尝试日志。Action-200 和 Spatial-200 的动作沿用同一条专家标注。

### 自采全景教师闭环实验

`data_builder.dog_teacher` 复用自采数据的 Token Plan Responses API 配置和标注器的透视投影、可见比例与纯视觉 EgoSphere。默认从 `/home/xiaofeng/datasets/dog_dataset/samples` 用种子 42 选取 5 个样本，优先覆盖不同全景图。标注信息只用于本地评估。每次请求发送当前 RGB、EgoSphere、目标描述和必要姿态信息。

在仓库根目录运行。默认读取 `configs/token_plan.local.json`，凭据文件可用 `--api-config` 指定。

```bash
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python
"$PYTHON" -m data_builder.dog_teacher --prepare-only
"$PYTHON" -m data_builder.dog_teacher --model qwen4-max --samples 5 --max-steps 8 --seed 42
"$PYTHON" -m data_builder.dog_teacher --resume
```

`--prepare-only` 保存抽样清单且不发起 API 请求。`--sample sample_000045` 只跑清单内的指定样本。`--source` 和 `--output` 可配置输入和输出。启动与续跑都复用已有清单、已结束的轨迹和已落盘的响应。上次中断时若请求结果未知，续跑会将该轨迹标为 `interrupted_request`，保留现场并停止当前批次。再次续跑可处理其他样本。

默认输出目录为 `/home/xiaofeng/datasets/dog_teacher_test`。根目录的 `manifest.json` 固定样本和实验配置，`summary.json` 保存汇总。每个样本独立保存 `panorama.png`、`source_meta.json` 和 `trajectory/`。其中 `trajectory.json` 沿用人工轨迹的 `observations`、`steps` 及前后姿态字段，并使用 `teacher_` 前缀标记轨迹来源。`frames/` 保存双图，`requests/` 保存请求提示、原始响应和请求日志。

主动 STOP 或达到请求上限时，最终目标框可见比例达到 80% 即记为搜索成功。主动 STOP 成功率只以自主 STOP 的轨迹为分母，其余两项比例以已结束的轨迹为分母。初始观测计为第 0 步，第 8 次 MOVE 的执行结果也计入曾达 80% 的统计。居中误差为最终视轴与标注目标中心的球面夹角，累计旋转为 yaw 与 pitch 的绝对行程之和。重访使用 5° 的 yaw 和 pitch 容差。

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

### EXP003 4B BF16 LoRA 可行性验证

EXP003 使用本地 `Qwen3-VL-4B-Instruct` 的 BF16 基座权重，沿用 EXP001 的 HOS 数据、Prompt、双图预处理、2048 Token 上限和训练参数。视觉编码器和 Projector 冻结，LoRA 仅注入语言模型的 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`。单卡运行，禁用量化、CPU Offload 和 DeepSpeed。

在项目根目录用 `qwen_vl` 逐条运行。每次试训取 Train 和 Val 各前 16 条，以批大小 1、梯度累积 8 完成两次 optimizer 更新。试训沿用 EXP001 的零 Warmup 覆盖，使第一步就产生权重更新。有效配置保存在 `smoke_config.json`。

```bash
conda activate qwen_vl
exp_config=exp003_qwen3vl4b_hos_lora
python -m training.train_lora smoke --config "$exp_config" --lora-rank 16
python -m training.train_lora smoke --config "$exp_config" --lora-rank 32
python -m training.train_lora smoke --config "$exp_config" --lora-rank 64
```

三个 Rank 的 Alpha 依次为 32、64、64。结果写入 `outputs/training/EXP003_qwen3vl4b_hos_lora_r<rank>-smoke/`。`smoke_report.json` 记录参数量与可训练比例、模型就绪时的显存、训练和验证阶段的 PyTorch 显存峰值、每次 optimizer 更新耗时、Loss、梯度范数、序列长度及 RGB／EgoSphere Token 数。序列触及上限会使检查失败，报告保留已观察到的样本和错误。`status: passed` 要求两步均跑满梯度累积、检查到权重更新、通过小规模验证，并在 GPU 上重载最终 Adapter 逐张量核对。重跑可传 `--output-dir` 指向新的空目录。

`python -m training.train_lora prepare --config "$exp_config"` 将 EXP003 登记到实验注册表。Token 审计可运行 `python -m training.audit --config "$exp_config"`。正式训练使用完整的 `hos_train` 和 `hos_val`，保留 `hos_test` 供离线评估。Rank 64、Alpha 64，Warmup Ratio `0.03`，共 3 Epoch、810 次优化器更新。每 90 次更新进行一次周期验证，第 270、540、810 步各保留一个可续训的 Adapter Checkpoint。

```bash
python -m training.train_lora train --config exp003_qwen3vl4b_hos_lora
```

正式目录为 `outputs/training/EXP003_qwen3vl4b_hos_lora_r64/`。日志保存在 `logs/`，Loss 曲线、训练和验证汇总及峰值显存在 `metrics/attempt-*/`，实验元数据和数据清单在正式目录下，最终适配器发布到 `final_adapter/`。续训时传 `--resume` 及 `checkpoints/attempt-*/checkpoint-<step>` 对应的完整路径，续训会创建新的尝试目录。

评估服务使用配套的 4B 基座和 `aprs_qwen3_vl` 模板。服务发布 `Qwen3-VL-4B-Instruct` 和 `aprs-exp003` 后，可运行 `python -m evaluation.offline --model base4b`、`python -m evaluation.offline --model exp003`，再用 `python -m evaluation.compare --models base4b exp003` 对比。实机评估也接受 `--model exp003`。评估某次试训 Adapter 时，可用 `--served-model` 指定该 Adapter 的服务名，并用 `--model-revision` 标注 Rank 或 Checkpoint。

### EXP004 自采数据 4B BF16 LoRA

使用 `qwen_vl` 环境、原始本地 Qwen3-VL-4B-Instruct 和
`/home/xiaofeng/datasets/APRS_Dog_SFT_v1`。加载 `dog_train`（355 条）和
`dog_val`（23 条），`dog_test`（24 条）留作独立评估。沿用 EXP003 的模板、双图处理、
65,536–737,280 像素预算和 2048 Token 上限。配置使用 BF16、LoRA Rank 16、
Alpha 32、学习率 1e-4、Batch Size 1、梯度累积 8、5 个 Epoch 和种子 42。
视觉编码器和投影层冻结，每轮保存一个可续训的 Checkpoint 并执行验证。

```bash
conda activate qwen_vl
exp_config=exp004_qwen3vl4b_dog_lora
python -m training.train_lora prepare --config "$exp_config"
python -m training.train_lora smoke --config "$exp_config"
```

冒烟测试通过同一 SFT 处理器计算 Train 和 Val 的实际视觉 Token 和序列长度，
优先选取负载较高的各 16 条，执行两次完整优化器更新并验证。报告同时记录 CUDA 分配和
预留峰值、NVML 显存采样、实际视觉 Token、耗时、Loss 以及适配器重载结果。
默认输出目录为 `outputs/training/EXP004_qwen3vl4b_dog_lora-smoke/`。
再次试训可用 `--output-dir` 指定独立空目录。

启动正式训练及从第一轮 Checkpoint 续训的命令分别为：

```bash
exp_config=exp004_qwen3vl4b_dog_lora
exp_dir=outputs/training/EXP004_qwen3vl4b_dog_lora
python -m training.train_lora train --config "$exp_config"
# 中断后使用已有的最新完整 Checkpoint。以下以第一轮为例。
python -m training.train_lora train --config "$exp_config" \
  --resume "$exp_dir/checkpoints/attempt-0001/checkpoint-45"
```

按当前 Train 大小，每轮预计 45 次优化器更新，总计 225 次。正式输出保存生效配置、
数据指纹、训练及验证指标和曲线、逐次运行日志、环境记录及适配器。续训使用同一配置、数据、
基座和依赖，生成独立尝试目录。试训产物不进入正式训练的恢复流程。

### EXP005 自采数据 EgoSphere 空间标记对照

EXP005 从原始 Qwen3-VL-4B-Instruct 训练，继承 EXP004 的 BF16 LoRA 超参数与图像预算。
它使用独立的 `/home/xiaofeng/datasets/APRS_Dog_SFT_v2_overlay`。清单、当前 RGB、目标描述、
动作标签及划分沿用 v1，只对动作前的 EgoSphere 调用 `EgoSphere.render()`。回放只读取
已标注的局部 RGB 和对应姿态，包含当前及更早的观测，轨迹线终止于当前朝向。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
python -m data_builder.dog_overlay --previews outputs/evaluation/exp005/overlay_previews
python -m training.audit --config exp005_qwen3vl4b_dog_overlay_lora
python -m training.train_lora train --config exp005_qwen3vl4b_dog_overlay_lora
```

数据构建只接受尚不存在的输出目录，已经生成数据时可直接运行后续命令。
训练结果和续训 Checkpoint 在 `outputs/training/EXP005_qwen3vl4b_dog_overlay_lora`。
续训时在同一条训练命令后加 `--resume <本实验的完整 Checkpoint>`。

训练完成后，在第一个终端从仓库根目录启动模型服务：

```bash
conda activate qwen_vl
base=/home/xiaofeng/models/Qwen3-VL-4B-Instruct
adapter="$PWD/outputs/training/EXP005_qwen3vl4b_dog_overlay_lora/final_adapter"
env -u PYTHONPATH HF_HUB_OFFLINE=1 vllm serve "$base" \
  --host 127.0.0.1 --port 9002 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype bfloat16 --max-model-len 2048 --enforce-eager \
  --gpu-memory-utilization 0.82 --max-num-seqs 1 \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --generation-config vllm \
  --enable-lora --max-lora-rank 16 --lora-modules "aprs-exp005=$adapter"
```

在第二个终端从仓库根目录运行：

```bash
conda activate qwen_vl
python -m evaluation.dog_rollout --egosphere-mode overlay
```

评测沿用 EXP004 的非训练样本筛选、初始姿态、10 步上限和有效 STOP 判定。
结果在 `outputs/evaluation/exp005/nontrain/index.html`，页面展示的是送入模型预处理前的 EgoSphere。
EXP004 原命令继续使用纯视觉记忆。需要在 overlay 条件下评测原始基座时，可用
`--models base4b --output outputs/evaluation/exp005/nontrain-base4b`。

### 闭环评测离线统计与配对对比

在仓库根目录读取两个已保存的 Dog rollout 结果。默认对比 EXP004 和 EXP005，无需启动模型服务。

```bash
conda activate qwen_vl
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
python -m evaluation.rollout_compare \
  --left-run outputs/evaluation/exp004/nontrain --left-model exp004 \
  --right-run outputs/evaluation/exp005/nontrain --right-model exp005 \
  --output outputs/evaluation/comparisons/exp004_vs_exp005
```

`--output` 使用一个尚不存在的目录。归档迁移后，可以用 `--left-sft` 和 `--right-sft` 指定各自的
SFT 目录，程序读取其中的划分注册和相机参数。val/test 按注册清单中的唯一 `trajectory_id` 匹配，不含
同全景的额外样本。val+test 合并两者后重新统计。报告另含其余非训练样本和全体非训练样本。
`tasks.csv` 中的 `panorama_split` 用于区分同全景额外样本与未登记全景。

- **配对与审计**。按 `sample_id` 核对计划、划分、初始和目标 PT、相机参数、终止原因和轨迹索引。
  目录中额外出现的轨迹、缺失或不一致的任务都会列出。汇总采用两边均通过核对的同一批样本。
  存在配对异常时，程序仍写出审计和可用结果，并返回非零退出码。历史请求参数若未保存，报告会区分
  代码中的设置与无法核验的实际运行配置。
- **MOVE、决策和 STOP**。初始视角为 MOVE 0，参与 TDR、最高可见率与首次发现步数。
  每次产生一个后继观测的 MOVE 计 1，含零位移 MOVE。每条推理请求计一次决策，含 STOP 和终止于
  解析或 API 错误的请求。STOP 不计 MOVE，每条任务最多一次。比较表同时给出所有、成功和共同成功
  任务的 MOVE 与决策均值。首次发现取首次达到 80% 的观测所对应的 MOVE 次数，只在已发现任务中平均。
- **结果与失败**。SR 为最终 STOP 且该时刻可见率 ≥80% 的任务比例，TDR 为任一观测可见率 ≥80%
  的任务比例。最高可见率先按任务取最大值再平均。STOP Precision 为成功数除以 STOP 数，发现后成功率
  为成功数除以发现数。错误 STOP、耗尽决策预算、HTTP 请求超时、无效动作和其他 API 错误分别计数。
- **视野重叠**。在 720×360 ERP 上按记录的 PT 和 FOV 重投影针孔视野掩码。用纬度边界正弦之差加权，
  计算当前视野与此前视野并集的交集面积除以当前视野面积。初始视角只加入并集。首次发现所对应的
  MOVE 仍计入搜索阶段，从下一次 MOVE 起计入发现后阶段。组均值按对应阶段的 MOVE 汇总，
  无 MOVE 时为 N/A。
- **旋转与延迟**。累计旋转量取执行前后 PT 的最短环形 yaw 差和实际 pitch 差的绝对值之和。
  单步耗时按请求计权，单任务总耗时加总该任务的 HTTP 请求时间，含 STOP 和失败请求，再按任务平均。
  缺失的用时不填零。缺少可见率时尝试用通过原始指纹核对的样本标注、FOV 和保存的 PT 重建。
  无法可靠计算的数据在 JSON 中为 `null`，在 CSV 和 Markdown 中为 `N/A`。

输出包括 `summary.json`、`metrics.csv`、`metrics.md`、`tasks.csv`、`success_discovery.png`、
`search_steps.png`、`overlap_rotation.png` 和 `visibility/` 下的分页逐任务曲线。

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

## 本地实验归档

EXP004–EXP007 的原始研究材料、复现记录与离线回放保存在工作区的
`experiment_archive/`。`experiment_archive/README.md` 为总索引。
该目录由 Git 忽略，迁移时请单独复制完整目录。用
`python tools/verify_experiment_archive.py experiment_archive` 校验 SHA-256。
用 `python -m http.server 8768 --bind 127.0.0.1 --directory experiment_archive`
启动回放，在浏览器打开 `http://127.0.0.1:8768/`。

## APRS 官方 Train 小 FOV 人工搜索标注

小 FOV 标注工具读取 `/home/xiaofeng/datasets/APRS/ARPS_datasets/data/train.parquet` 和 `train/`。
按官方加载器的字段定义，`Pt_Theta/Pt_Phi` 提供初始朝向，
`Box_Theta/Box_Phi` 提供目标视角，`Box_X/Y/W/H` 提供 ERP 像素框。
当前标注读取尺寸清洗后的 Train，默认旋转步长为 5°。界面中的编号记忆参考 PanoSeeker 的 EgoSphere。
[APRS 官网](https://henghuiding.com/APRS/) · [官方加载器](https://github.com/FudanCVL/APRS/blob/main/aprs/dataset.py) · [PanoSeeker](https://github.com/FudanCVL/APRS#-method-panoseeker)

历史 15° 原始 Train 标注基线如下。

- 官方 Train 共 **8,540** 条、**3,480** 张全景图。ALLO 4,057、UNIQ 3,096、EGO 1,002、MULTIHOP 385。
- **4,953** 条候选来自 **2,910** 张全景图。ALLO 2,839、UNIQ 1,569、EGO 338、MULTIHOP 207。
- 3,584 条在以官方起点为基准的 15° 可达姿态中都达不到 80% 目标框可见率。另有 3 条缺少官方初始朝向，任务清单保留这些原始记录。

相机 HFOV 52.76°、VFOV 31.18°，RGB 1920×1080，EgoSphere 1920×960。可见率以原 ERP 目标框内
256×256 个均匀采样的像素坐标为分母，计算落入相机视锥的比例。筛选遍历起点定义的 yaw/pitch 离散姿态，
并对可能达标的姿态采用与 STOP 一致的计算。宽度方向跨缝的框按周期坐标处理。

### 启动与操作

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
OPENBLAS_NUM_THREADS=1 python -m tools.aprs_annotator.small_fov --step-deg 5 --prepare
python -m tools.aprs_annotator.small_fov --step-deg 5
```

浏览器打开 [http://127.0.0.1:8877](http://127.0.0.1:8877)。首次启动会建立候选目录，之后复用相同 Train 指纹和相机配置的清单。
`--prepare` 可独立打印统计。可用 `--dataset`、`--output` 和 `--port` 选择路径或端口，服务仅监听本机。打开旧版标注时指定 `--step-deg 15`。
通过 SSH 使用时，可转发同一端口，例如 `ssh -L 8877:127.0.0.1:8877 <主机>`。

目标描述并排显示英文原文和简体中文译文。小 FOV 数据集的译文存放在 `metadata/descriptions.zh-CN.json`，
由本地 Qwen3-VL-4B-Instruct 重译。没有该文件时读取项目既有的 `.cache/aprs_annotator/descriptions.zh-CN.json`。
可用 `--translations` 指定其他译文文件。译文供网页阅读，SFT 使用官方英文描述。

1. 读目标描述，点击编号 EgoSphere 选择方向。初始 yaw 位于画布正中。yaw 取最短相对角，半圈统一记为 +180°。pitch 在 ±90° 内按当前步长吸附。两轴可以同时移动多个单位。吸附到当前姿态的点击不计步。
2. 通过「查看观测」回看已有姿态和相对动作。撤销可回到上一观察；如果刚按过 STOP，第一次撤销先撤回 STOP。每步自动保存，服务重启后恢复上次活跃任务。
3. 找到目标后按 STOP 查看判定。达标后选择「保存并进入下一条」发布轨迹。未达标可撤销继续搜索，也可保存失败记录。跳过同样保存记录。默认待标注队列按固定种子打散，优先较少访问的场景，候选充足时避开刚打开的场景。
4. 通过类型、全景文件名、状态筛选打开草稿和历史任务。「编辑轨迹」允许重新标注已保存轨迹。再次通过 STOP 并保存后发布新版，历史版本保留以便复核和访问既有导出。打开或重新开始任务时自动展示辅助全景、目标框和官方目标视角，并记录 `assisted`。可点击「返回第一人称」收起辅助画面，任务会保留已使用辅助的记录。
5. 用页面的「导出 ShareGPT」，或退出服务后运行 `python -m tools.aprs_annotator.small_fov --export`。导出采用 action-only，每步使用执行前的 RGB 和编号 EgoSphere；STOP 单独占一条。只导出已发布且 STOP 达标的轨迹，文件中带辅助标记。图像路径相对于 `sft/`，使用 LLaMA-Factory 时将 `dataset_dir` 指向该目录，`media_dir` 留空或同样指向该目录。

### 方向辅助与搜索意图

- 俯视方向盘以全景绝对 yaw 为刻度，`F/B/L/R` 对应相机的前、后、左、右。EgoSphere 上的 `FRONT/BACK/LEFT/RIGHT` 随视角更新，纵向引导线对应各方向的经度。回看时显示所选观测的方向。
- 在 EgoSphere 上悬停时查看吸附后的绝对 yaw、pitch、相对旋转量以及下一步 FOV 轮廓。点击应用预览中的旋转。按 `A`、`D` 或 `B`，也可用方向盘旁的按钮，分别左转 90°、右转 90° 或掉头 180°。快捷旋转保持 pitch。方向盘旁的四个微调按钮每次沿单轴移动一个标注步长。
- 可在旋转或 STOP 前选择 `spatial`、`semantic`、`explore`、`refine` 或 `stop`，也可留空。所选值写入对应帧的 `search_intent`，回看列表会显示该值。已有轨迹中缺少这个字段时按留空显示。
- 方向和预览由相机姿态、FOV 及初始对齐方向计算。引导标记绘制在网页画布上，保存的 RGB、EgoSphere 和 ShareGPT 动作标签沿用原格式。

### 沉浸式标注（实验）

同一个服务提供 [沉浸式标注](http://127.0.0.1:8877/vr) 和 [原二维标注](http://127.0.0.1:8877/)。
两个入口共用任务、草稿、撤销、STOP 判定和 ShareGPT 导出。

- 正式标注时在当前相机画面上拖动，松开后查看按当前步长吸附的候选方向，点击「确认旋转」才新增一步并更新 RGB 和记忆。按 `B` 可以直接选中掉头 180°。确认前继续显示上一次拍摄的画面。画面比例为 16:9，横纵 FOV 分别固定为 52.76° 和 31.18°。
- 「自由浏览」把完整 ERP 映射到 Three.js 球体内表面，相机固定在球心。拖动可连续转动，滚轮保持原 FOV。进入该模式会记录 `assisted`。自由浏览期间停止动作记录，返回正式标注后从上一次确认的姿态继续。
- 「切换 3D」以纯视觉 EgoSphere 作为记忆球纹理，可拖动回看黑底上的已观测区域和访问序号。同一位置的序号合并显示。可随时切回原编号 2D EgoSphere。
- Three.js 0.183.2 及 MIT 许可证随工具保存在本地，网页启动和使用期间无需从 CDN 加载。三维浏览需要 WebGL 2，正式标注和二维记忆仍可使用服务端图像。SFT 继续使用服务端 RGB 和原编号 2D EgoSphere。[Three.js 等距柱状全景示例](https://threejs.org/examples/#webgl_panorama_equirectangular)

### 本地产物

5° 标注默认保存到 `/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_5deg`，导出注册名为
`aprs_small_fov_5deg_blind` 和 `aprs_small_fov_5deg_assisted`。15° 标注默认目录为
`/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV`。

```text
panoramas/                         同一场景共用一份原图
tasks/train.json                   原始 Train 行、筛选结果与可达姿态
tasks/train-000000/trajectory.json  逐步姿态、动作、STOP、历史和发布版本
tasks/train-000000/frames/          每步的 *_rgb.png、*_egosphere_raw.png、*_egosphere_numbered.png
sft/                              blind.jsonl、assisted.jsonl、dataset_info.json
metadata/                         版本、相机、中文译文、恢复游标、统计和示例
```

旧目录在下次启动标注服务或运行 `--export` 时迁移，原轨迹和图像目录保留在
`metadata/layout-v1-backup/`。迁移复用已有 PNG 文件，发布轨迹、草稿、失败记录和续标位置随新目录保留。

闭环推理可创建 `EgoSphere(1920, 960, center_on_initial_pan=True)`，对每次实际取得的相机观测调用一次
`update(Observation(...))`，然后用 `render_numbered()` 得到与 ShareGPT 相同的视觉输入。重复访问的
编号在视角中心附近合并排列，经度边缘周期绘制。`rgb` 返回独立的纯视觉数据。

### APRS SmallFOV v1 的 4B BF16 LoRA

`EXP008` 使用冻结的 `/home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v1`。
沿用 4B BF16 LoRA Rank 64、原图像预算、2048 Token 上限和 3 轮训练。单卡微批量为 1，
梯度累积 8。490 条样本全部用于训练，每轮保存可续训 Checkpoint。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
env -u PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  /home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m training.train_lora train --config aprs_small_fov_v1_lora
```

命令先运行训练并保存 `outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64/final_adapter/`。
训练进程退出后，新进程从磁盘加载基座和 Adapter，逐张量核对并运行一次双图前向，结果写入
`adapter_verification.json`。将 `train` 改为 `smoke` 可试训两步，随后执行同样的独立重载验证。

### SmallFOV 人工标注增量数据

在项目目录使用 `qwen_vl` 环境运行 `python -m data_builder.aprs_small_fov_sft`，可从冻结的
`APRS_SFT_SmallFOV_Train_v2` 和主标注目录 `APRS_SFT_SmallFOV` 构建 `APRS_SFT_SmallFOV_Train_v3`。
脚本读取任务的已发布轨迹，保留旧训练清单及图像，并按任务去重。新增轨迹需通过原 STOP 条件，
且全景图 ID 和文件 SHA-256 需避开 RL 验证集、两个 SmallFOV 测试清单和完整官方 Test。
输出目录需尚未存在。结果沿用原 ShareGPT 注册名 `aprs_small_fov_v1`，统计及逐任务核查结果见
`metadata/incremental_report.json`。请在标注服务退出后运行，以读取一致的发布快照。

后续继续追加 V3 时，使用 `--baseline /home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v3`
和 `--output /home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v3_next` 构建独立副本。
核对报告后保留旧 V3 快照，再将新副本改名为 V3；切勿覆盖 V1/V2。
内部标注协议版本仍保留原标识，目录改名不改变数据协议。

构建独立 v4 快照时，显式指定元数据版本，并同时保护 Test400 和原有验证/测试集：

```bash
python -m data_builder.aprs_small_fov_sft \
  --baseline /home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v3 \
  --output /home/xiaofeng/datasets/APRS/APRS_SFT_SmallFOV_Train_v4 \
  --output-version v4 \
  --holdout /home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV val \
  --holdout /home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV test \
  --holdout /home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_200 test \
  --holdout /home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400 test
```

报告包含平均、最短、最长轨迹步数（含最终 STOP）。迁移后将训练的 `dataset_dir` 和
`media_dir` 指向解压目录，数据注册名仍为 `aprs_small_fov_v1`。EXP008/EXP011/EXP012
启动入口会检查各自冻结的数据版本；后续训练 v4 时需配置对应的新实验，不能直接替换旧实验的数据目录。

v4 后续按人工确认的官方 Train/Test 划分整理：允许同全景不同任务，自建 RL 临时验证集
不再作为 SFT 排除条件。构建时使用 `--holdout-level task`，并仅显式传入完整本地 Test、
Test200 和 Test400 三个 `--holdout`（省略 RL）。完整官方 Test 仍自动检查。
任务匹配同时使用全景 ID 或原图 SHA-256，以及描述、类别、初始姿态和目标框。
相同任务仍去重；已有的 `--holdout-level panorama` 默认行为保持不变，供需要全景隔离的实验使用。

### EXP011 · APRS SmallFOV 增量 SFT

EXP011 使用 Train_v2 的 168 张全景、170 条搜索轨迹和 922 条单步样本。以 EXP008 的 490 条样本为对照，
从原始 Qwen3-VL-4B-Instruct 基座训练新的 Adapter。数据注册名为 `aprs_small_fov_v1`。
`aprs_small_fov_v2_lora` 继承 EXP008 的配置，仅覆盖数据集与输出目录。单卡 BF16 LoRA 使用
Rank 64、Alpha 64、Dropout 0.05、学习率 1e-4、3 Epoch、单卡批大小 1 和梯度累积 8。

在算家云服务器同步代码并设置路径。EXP008 也支持这两个环境变量，运行时请指向对应的冻结数据集。

```bash
cd /root/sj-tmp/APRS_Lab
git switch main && git pull --ff-only origin main
export APRS_SMALL_FOV_MODEL_PATH=/root/sj-fs/models/Qwen3-VL-4B-Instruct
export APRS_SMALL_FOV_DATASET_PATH=/root/sj-tmp/datasets/APRS_SFT_SmallFOV_Train_v2
```

先在 CPU 上核对数据清单和图片指纹并登记实验。可另做全量双图 Token 与动作标签审计。

```bash
CUDA_VISIBLE_DEVICES="" /root/miniconda3/bin/python -m training.train_lora prepare --config aprs_small_fov_v2_lora
CUDA_VISIBLE_DEVICES="" /root/miniconda3/bin/python -m training.audit --config aprs_small_fov_v2_lora
```

在单张 RTX 4090D 上先运行两步试训，再开始正式训练。试训输出到独立的 `-smoke` 目录。

```bash
env -u PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/bin/python -m training.train_lora smoke --config aprs_small_fov_v2_lora
env -u PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/bin/python -m training.train_lora train --config aprs_small_fov_v2_lora
```

正式实验目录为 `outputs/training/EXP011_qwen3vl4b_aprs_small_fov_v2_lora_r64/`，包含
`logs/`、`checkpoints/`、`metrics/` 和训练结束后生成的 `final_adapter/`。
试训和正式训练结束后都会启动独立进程，从基座重载保存的 Adapter 并校验权重和双图前向。
中断后沿用相同环境和配置，传入本次 EXP011 的完整 Checkpoint。以下命令自动选择最新完整的一份。

```bash
exp_dir="$PWD/outputs/training/EXP011_qwen3vl4b_aprs_small_fov_v2_lora_r64"
checkpoint="$(/root/miniconda3/bin/python - "$exp_dir" <<'PY'
import sys
from pathlib import Path
from training.exp001 import complete_checkpoint

checkpoints = Path(sys.argv[1]).glob("checkpoints/attempt-*/checkpoint-*")
latest = max((p for p in checkpoints if complete_checkpoint(p)),
             key=lambda p: (int(p.name.removeprefix("checkpoint-")), p.parent.name), default=None)
if latest is None:
    sys.exit("No complete EXP011 checkpoint found.")
print(latest)
PY
)" && env -u PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/bin/python -m training.train_lora train --config aprs_small_fov_v2_lora --resume "$checkpoint"
```

## EXP008 · APRS 官方 Test 闭环搜索

### 官方协议核查

- 本机发布版的 `data/test.parquet` 有 **2,559** 条任务、**1,491** 张独立全景，含 EGO **367**、ALLO **1,021**、UNIQ **1,023**、MULTIHOP **148**。Test 有 23 个字段，原图位于 `test/`，包括 JPG 和 PNG。论文 §3.2 和 §5.1 给出全基准 7,420 条、4,971 场景和 7:3 划分，实际发布行数按 Parquet 统计。公开下载的 `data/` 只有 Train/Test 两份 Parquet，本机两者的字段中均没有掩码。本阶段也没有可与 Test 行对应的独立真值 masks。[论文 §3.2](https://arxiv.org/html/2607.02497v1#S3.SS2) · [官方数据下载](https://huggingface.co/datasets/FudanCVL/APRS_dataset)
- 官方加载器用 `Pt_Theta/Pt_Phi`（度）作为初始 yaw/pitch，用 `Box_Theta/Box_Phi`（度）作为目标框中心。框采用 ERP 左上角 `Box_X/Box_Y` 及宽高 `Box_W/Box_H`，另有 `*_Norm`。ERP 左端为 yaw −180°，右端为 +180°，上端 pitch +90°，下端 −90°。这里以发布的框中心计算搜索角误差，论文公式中的真实掩码质心无法从这批文件独立复核。[官方加载器](https://github.com/FudanCVL/APRS/blob/06cd0a07076285bcc6df1dc225880142d12cf1a0/aprs/dataset.py) · [官方几何](https://github.com/FudanCVL/APRS/blob/06cd0a07076285bcc6df1dc225880142d12cf1a0/aprs/geometry.py)
- 论文 §3.3 的 SR 同时要求最终方向至真值质心的球面距离小于 τ，以及预测分割掩码 IoU ≥ 0.5。论文没有给出 τ 数值。公开环境的 `SUCCESS_TAU_RAD = 0.3`，约 **17.19°**，这是 `is_target_centered` 的默认值。是否用此值生成论文结果表尚无法确认。[论文 §3.3](https://arxiv.org/html/2607.02497v1#S3.SS3) · [官方环境配置](https://github.com/FudanCVL/APRS/blob/06cd0a07076285bcc6df1dc225880142d12cf1a0/aprs/config.py) · [官方环境实现](https://github.com/FudanCVL/APRS/blob/06cd0a07076285bcc6df1dc225880142d12cf1a0/aprs/environment.py)
- 论文按成功任务报告 AS，并以逐次大圆距离的累计路径计算 SPL。§4.3 的对齐发生在 STOP 之后，公开对齐模块调用 `env.step`，会增加环境内部的计数。公开提交 `06cd0a0` 提供了数据读取、投影、环境、对齐和 SAM-3 自身评测工具。在该提交中未找到复现 APRS 主结果表的端到端评测入口，无法确认论文 AS 是否计 STOP 或对齐动作，也无法确认论文 SPL 是否计对齐位移。[论文 §4.3](https://arxiv.org/html/2607.02497v1#S4.SS3) · [官方对齐实现](https://github.com/FudanCVL/APRS/blob/06cd0a07076285bcc6df1dc225880142d12cf1a0/panoseeker/alignment.py) · [公开代码树](https://github.com/FudanCVL/APRS/tree/06cd0a07076285bcc6df1dc225880142d12cf1a0)
- 本阶段只评分搜索。官方 SR、AS、SPL 和 mIoU 在 JSON 和回放中分别保留为 `null` 并附原因。论文 §5.1 使用 120°×90° 的模型 RGB 视场，本项目沿用 EXP008 的 52.76°×31.18°、1920×1080 RGB 和 1920×960 编号 EgoSphere。[论文 §5.1](https://arxiv.org/html/2607.02497v1#S5.SS1)

### 本项目搜索口径和固定任务清单

每次模型只收到官方描述、当前 RGB 和以初始 yaw 居中的历史编号 EgoSphere。模型沿用 EXP008 训练的系统提示、图像预算和 `aprs_qwen3_vl` 双图模板。从官方 `Pt_Theta/Pt_Phi` 出发，最多 20 次决策，MOVE 的 yaw 和 pitch 都以 15° 为单位。无效动作结束该任务。官方目标框、最佳观察位姿和可见率只用于离线评分及回放。

- CR = 主动 STOP 比例。TDR = 任一已观察位姿（含初始及最后 MOVE 后的画面）目标框可见率达到 80% 的比例。可见率采用标注工具相同的原 ERP 框内 256×256 均匀采样。SR_search = 主动 STOP 且终点可见率 ≥80%。
- AS_search = 成功轨迹决策数均值，含 STOP。另记成功轨迹 MOVE 数均值。SPL_search 采用论文的大圆距离公式，成功使用 SR_search。最短长度是官方起点到官方框中心的大圆角距。实际长度是所有执行 MOVE 的大圆角距之和。单位均为度，成功且两个长度都为零时记为 1。
- 重访率按 MOVE 后重新到达已访问姿态的次数除以 MOVE 数。重复面积率按 MOVE 后观测 footprint 中已见 ERP 像素数除以 MOVE 后总观测像素数。覆盖率按最终累积已见 ERP 像素比例取任务均值。无效动作率按无效决策除以全部已评分决策计算。
- Mean Visibility 按终点目标框可见率取任务均值。Mean Angular Error 按终点视轴与官方目标框中心的大圆角距取任务均值，单位为度。
- 正式入口 `full1448` 直接使用独立数据集 `APRS_Test_SmallFOV/tasks/test.json` 的全部 **1,448** 条入选记录。EGO、ALLO、UNIQ、MULTIHOP 分别为 **120、787、461、80** 条。历史 `prepare`、`pilot5` 和 `test100` 入口仍可使用各自的计划与结果目录。
- SR_search、AS_search 和 SPL_search 均为本项目的搜索阶段指标。Seek 论文的官方指标还涉及分割、IoU 和最终对齐，另列于 JSON 的 `official_metrics`。

### 运行

终端一启动本地 EXP008 推理服务。命令选择第 0 张 GPU，采用 BF16、2048 Token 上限和 0.82 显存比例，允许同时处理两个请求。评测客户端仍默认串行。启动前用 `nvidia-smi` 确认所选卡的空闲显存。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
base=/home/xiaofeng/models/Qwen3-VL-4B-Instruct
adapter="$PWD/outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64/final_adapter"
env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/qwen_vl/bin/vllm serve "$base" \
  --host 127.0.0.1 --port 9016 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype bfloat16 --seed 42 --max-model-len 2048 --enforce-eager \
  --gpu-memory-utilization 0.82 --max-num-seqs 2 --generation-config vllm \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --enable-lora --max-lora-rank 64 \
  --lora-modules "aprs-exp008=$adapter"
```

终端二运行正式全量评测。评测启动前校验测试清单、全景副本、训练输入和已加载的 Adapter。加上 `--check-only` 可离线核对测试集和本地模型文件。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_test full1448 \
  --dataset /home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV \
  --model outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64 \
  --base-url http://127.0.0.1:9016/v1 \
  --output outputs/evaluation/aprs-test/EXP008_smallfov_full1448
```

中断后在终端二原样重跑上述命令。程序核对运行清单，跳过已提交 `trajectory.json` 的任务，并从官方初始姿态重试其余任务。每次模型 API 异常最多尝试 3 次，单条任务用尽重试后会保留错误与已有输出并继续。运行期间逐条打印进度、累计 SR_search、平均决策步数和预计剩余时间。

### 任务级并发与性能对照

`full1448` 支持 `--concurrency 1`（默认）和 `--concurrency 2`。双并发任务共享同一服务及同一组权重，每个任务独立维护相机和 EgoSphere，并按步串行请求。并发数可以在续跑时切换，原正式目录与已完成任务可继续使用。Ctrl+C 后，进行中的决策在当前请求及其重试完成或超时后结束，未评分任务下次从初始视角重试。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_test full1448 \
  --concurrency 2 --output outputs/evaluation/aprs-test/EXP008_smallfov_full1448
```

固定子集性能测试使用 `benchmark`，要求提供入选任务 ID 的 JSON 数组及独立输出目录。两组应在同一个服务上使用同一清单及同样的生成参数，计时前分别预热。为控制先后顺序带来的缓存差异，本次对照使用 `--no-enable-prefix-caching --mm-processor-cache-gb 0`。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
bench=outputs/evaluation/aprs-test/EXP008_concurrency_benchmark_controlled
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_test benchmark \
  --task-list "$bench/tasks.json" --concurrency 1 --output "$bench/repeat-c1"
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_test benchmark \
  --task-list "$bench/tasks.json" --concurrency 2 --output "$bench/repeat-c2"
```

本机 RTX 5060 Ti 16 GB 的受控对照中，两组各执行 81 次模型请求，端到端用时 113.17 秒和 75.27 秒，实际加速 1.50 倍。采样峰值显存分别为 12,157 MiB 和 12,153 MiB，SR_search 均为 50%。双并发组 277 次采样观测到两个请求同时运行，未采样到等待队列。

对照目录包含 `comparison.csv`、固定十条任务清单、逐任务轨迹、显存与利用率采样及服务端请求计数。模型吞吐以 vLLM 已完成请求数除以闭环端到端耗时计算。`validation.json` 记录逐任务对照及正式目录前后校验。

结束后，终端、`summary.json` 和 `summary.csv` 自动给出整体及四类任务的指标。若仍有技术失败，汇总会标明已评分、待重试和未运行数量，以已评分任务计算指标，命令以状态 1 结束。逐任务结果位于 `exp008/<task-id>/trajectory.json`，历次尝试的逐步 RGB、编号 EgoSphere 和失败记录位于对应的 `attempt-*/`。完整跑一遍最多产生 60,816 张逐帧 PNG，后续重试会额外占用磁盘。

终端三启动静态回放。浏览器按需加载所选任务的轨迹，支持查看每步输入、响应、姿态和事后目标框。回放页面在评测启动、正常结束或 Ctrl+C 后更新。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
~/miniconda3/envs/qwen_vl/bin/python -m http.server 8780 --bind 127.0.0.1 \
  --directory outputs/evaluation/aprs-test/EXP008_smallfov_full1448
```

打开 [EXP008 全量闭环回放](http://127.0.0.1:8780/)。

## EXP011 · Mac BF16 闭环评测

Ubuntu 使用 `qwen_vl` 环境运行相机渲染、动作校验和评分。推理通过 Mac 的 MLX-VLM
`/chat/completions` 接口完成，无需 API Key。命令校验固定 200 条的抽样指纹和顺序，
默认运行前 10 条。先查看试测的 `summary.json`，确认服务与双图协议后，再显式指定 `--limit 200`。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B -m evaluation.aprs_test exp011-mac \
  --base-url http://192.168.1.113:8000 \
  --served-model /Users/liuzizhen/models/APRS/EXP011-BF16 --limit 10
```

默认输出目录为 `outputs/evaluation/aprs-test/EXP011_mac_bf16_test10` 和
`outputs/evaluation/aprs-test/EXP011_mac_bf16_test200`。原样重跑可从任务边界续跑。
程序跳过已评分的任务，从初始姿态重试出现 API 异常或中断的任务。回放可通过本地静态 HTTP
服务打开，例如 `python -m http.server 8780 --bind 127.0.0.1 --directory outputs/evaluation/aprs-test/EXP011_mac_bf16_test10`。
`summary.json` 记录评分结果、平均请求耗时和基于 API 返回 token 用量的端到端吞吐，
后者包含请求传输、预填充和生成时间。

对于在 `/v1` 下提供 OpenAI 兼容接口的 Mac 服务，`--base-url` 须包含 `/v1`。
使用 `--limit 2 --fail-fast` 可对固定清单前两条做串行试测，任何任务或 API 异常都会立即终止试测，
保留错误和已渲染的观测。更换推理服务时请指定独立的 `--output`。

客户端沿用 EXP008 的系统提示、RGB 与编号 EgoSphere 的顺序、预缩放和 PNG 编码，
以及 temperature 0、top_p 1、max_tokens 64。Mac 请求显式发送 seed 42。
Mac 的运行清单记录 EXP008 的模板指纹作为核对参考。正式比较还需在 Mac 上核对实际使用的
Tokenizer、渲染后的 Chat Template、视觉预处理和生效的生成配置。

### EXP011 · Mac MPS + PEFT 正式 200 条

```bash
cd /home/xiaofeng/workspace/APRS_Lab
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B \
  -m evaluation.aprs_test exp011-mac --formal \
  --base-url http://192.168.1.113:8000/v1 \
  --served-model /Users/liuzizhen/models/APRS/EXP011-BF16
```

首次运行前可加 `--prepare-only` 离线校验并导入已完成的两条。程序核对两条试测的推理设置与固定
200 条 EXP008 基线的共同评测协议，在 `outputs/evaluation/aprs-test/EXP011_mac_mps_peft_test200`
保存逐任务轨迹和 `index.html` 回放。每步请求一次，连续两次 API 异常或一次任务执行异常时暂停。
修复服务后重跑原命令，已评分任务会跳过，未评分任务从初始姿态开始。启动时核对 Mac 报告的
模型、BF16、MPS 和 Transformers + PEFT。

`pilot_comparison.json` 和 `pilot_comparison.csv` 记录前两条历史配对结果。
全部 200 条评分后自动生成 `paired_comparison.json` 和 `paired_comparison.csv`，记录两组指标、
EXP011 减 EXP008 的差值、逐任务结果、四类配对成败计数和搜索成功率的精确 McNemar 检验。

### 云端 OpenAI 兼容服务

`cloud` 入口复用同一套双图闭环。用 `--limit 5` 以种子 42 从固定 200 条中随机抽取五条，
用 `--limit 200` 按冻结清单顺序评测全部任务。命令需显式指定服务地址、模型名和独立输出目录，
客户端发送的 Authorization 为 `Bearer EMPTY`。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B \
  -m evaluation.aprs_test cloud --base-url http://xn-a.suanjiayun.com:60532/v1 \
  --served-model aprs-lora --limit 200 --concurrency 4 \
  --output outputs/evaluation/aprs-test/aprs_lora_cloud_test200_c4
```

云端的任务并发支持 1 至 8。同一轨迹的请求始终按决策顺序发送。重跑原命令会跳过已评分任务。
测试 8 并发时使用 `--concurrency 8` 和新的输出目录。两次运行的摘要记录评分、请求耗时和 token 用量。

## APRS SmallFOV 独立测试数据集

默认发布到 `/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV`。构建只读取官方 `data/test.parquet` 和
`test/` 全景图，用于数据核查和后续评测准备。每个入选场景复制一张原始全景，原图编码与字节保持一致。

### 筛选方法

- 相机 HFOV 52.76°、VFOV 31.18°。以每条任务的官方初始方向为动作格点原点，yaw 按 360° 周期包裹，
  pitch 保持在 ±90° 内，两轴间隔 15°。保存格点最大可见率和取得该值的合法姿态。
- 可见率沿用标注工具原 ERP 目标框内 256×256 个采样点的视锥占比。复用上一轮结果的可达见证作为初值，
  再用视锥平面保守上界裁剪格点。所有仍可能超过当前最佳值的格点都重新计算，因此求得的是此采样口径下的最大值。
- 最大值不足 80% 时，对连续 yaw/pitch 空间做分支定界。找到满足阈值的见证姿态则归为格点限制。若所有姿态区域都被
  证明无法达标，则归为目标框几何无法装入小视野。接近阈值时，额外在分段 yaw 区间上扫描细采样射线的允许 pitch
  区间以收紧上界。若预算内不能判定，保留为独立的未证实类别。
- `tasks/test.json` 和 `tasks/excluded.json` 合起来覆盖完整官方 Test。每条记录保留官方原始字段及用于追溯的
  `test-<Parquet 行号>`。入选组的 `panorama` 字段引用本地实体副本。被排除的场景可在浏览网页中只读回看官方原图。

### 构建与浏览

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m data_builder.aprs_small_fov_test
~/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_test_viewer
```

浏览地址为 [http://127.0.0.1:8781](http://127.0.0.1:8781)。可切换入选与未入选任务，对照官方框、初始 RGB
及最佳合法 RGB。预览在浏览时渲染。`metadata.json` 记录官方 Parquet 指纹、实体副本校验值和完整性检查。
`statistics.json` 记录各类别保留率、排除原因及尺寸和最大可见率分布。

当前发布包含 **1,448/2,559 条任务**和 **1,127/1,491 张全景**。保留：EGO 120/367、ALLO 787/1,021、
UNIQ 461/1,023、MULTIHOP 80/148。未入选中 132 条受格点限制，978 条在连续姿态下也无法达到阈值，
1 条缺少官方初始姿态。入选任务有 817 条可完整入框。

### 固定 200 条阶段性测试集

`APRS_Test_SmallFOV_200` 按源 `tasks/test.json` 的数组顺序，对 1,448 条入选任务使用
`random.Random(42).sample` 无放回抽样。源清单顺序和随机种子决定抽样结果。每条入选记录完整保留其原始 ID、
官方描述、目标框、初始朝向和最佳合法姿态，并复制字节一致的全景文件。非抽中任务留在原数据集，子集的
`tasks/excluded.json` 为空。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m data_builder.aprs_small_fov_test --sample-200
~/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_test_viewer \
  --dataset /home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_200 --port 8782
```

复用工具在 [http://127.0.0.1:8782](http://127.0.0.1:8782) 浏览这 200 条任务；原全量浏览入口仍使用 8781。
以后使用此数据集的 `tasks/test.json` 及 `sampling.json` 中固定的任务顺序。抽样清单记录种子、源清单指纹和
原始任务 ID。`metadata.json` 保存数据集 SHA-256、指纹覆盖范围、逐图哈希和完整性检查。
`statistics.json` 保存类别数量、最大可见率分布和全景字节数。构建会复核每条任务最佳姿态的 15° 格点约束，
并重算其 52.76° × 31.18° 视场内的官方框可见率。发布时需要一个尚未存在的输出目录。

该固定样本包含 **195 张独立全景**，EGO 17 条、ALLO 101 条、UNIQ 67 条、MULTIHOP 15 条。
最佳合法姿态的目标框可见率平均为 **96.44%**，最低为 **80.11%**，其中 **123 条**可完整入框。

## EXP009 · APRS SmallFOV 强化学习数据集

第一阶段生成 `/home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV`。官方 `data/train.parquet` 提供任务和全景，
沿用 EXP008 的 `train-<六位 Parquet 行号>` 任务 ID。以 EXP008 冻结的
`APRS_SFT_SmallFOV_Train_v1/train.jsonl` 和轨迹索引确认训练任务，排除同场景的其他任务。
官方 `data/test.parquet` 仅用于查重。场景查重同时比较文件名和全景图 SHA-256。

可达性沿用 SmallFOV Test 的 52.76° HFOV、31.18° VFOV、从官方初始姿态出发的 15° yaw/pitch 格点，
以及 ERP 目标框内 256×256 点的可见率。保留最佳合法姿态可见率至少 80% 的全部任务，
为未达标任务记录格点最大可见率。按全景场景抽取约 10% 至 RL Val，其余场景进入 RL Train。
场景划分和训练任务抽样分别以种子 42 初始化，从 Train 无放回随机抽取 300 条，
取相同顺序的前 10 和 50 条作为 `debug10` 和 `pilot50`。

- `panoramas/` 保存入选场景的全景实体副本。
- `tasks/{train,val}.json` 保存任务 ID、描述、类别、初始姿态和全景路径。
- `reward/targets.json` 按任务 ID 保存完整官方标注、目标框和球面坐标、最大可见率及最佳合法姿态，仅供环境、Reward 和人工审核使用。
- `manifests/{debug10,pilot50,train300}.json` 保存固定顺序的 Train 任务 ID。
- `audit/excluded.json`、`statistics.json`、`integrity.json` 和 `metadata.json` 保存排除记录、统计、完整性检查、来源与文件指纹。

后续策略输入沿用 EXP008 的官方描述、当前 RGB 和已观测 EgoSphere。全景和初始姿态在环境中用于生成观测，
目标真值和最佳姿态从 Reward 标注读取并留在环境端。数据集不含专家轨迹、推理文本或搜索轨迹。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m data_builder.aprs_small_fov_rl
~/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_test_viewer --rl
```

构建需要尚未存在的输出目录，可用 `--output` 指定新目录。打开 [EXP009 RL 数据浏览](http://127.0.0.1:8783/)。
网页支持 Train、Val 和固定子集切换，展示官方描述、全景上的官方框、初始 RGB 和最佳合法视角。
通过 SSH 访问时可用 `ssh -L 8783:127.0.0.1:8783 <主机>` 转发端口。

首次发布保留 **4,769 / 8,540** 条任务和 **2,816 / 3,480** 张全景，目录实际占用约 **1.32 GiB**。
RL Train 有 **4,299 条 / 2,535 张**，RL Val 有 **470 条 / 281 张**。
入选任务按类别计为 EGO 326、ALLO 2,743、UNIQ 1,504、MULTIHOP 196。最佳合法视角的可见率
平均为 **95.94%**，2,733 条任务可完整入框。官方 Train 和 Test 的文件名无交集，发现 4 张字节一致的
跨划分全景，涉及的 10 条 Train 任务已排除。RL Train、RL Val 与 EXP008 训练及官方 Test 均通过场景隔离检查。

后续实验暂定从 EXP008 继续更新 Rank 64 LoRA，以 Group Size 8、最多 20 次搜索决策、Clip Ratio 0.2
运行 GRPO。成功条件为主动 STOP 且目标框可见率至少 80%。本阶段仅发布数据和审核入口。
方法参考 [Seek to Segment §4.2](https://arxiv.org/html/2607.02497v1#S4.SS2)。

### EXP009 第二阶段 · GRPO Rollout 采样

采样器复用 EXP008 的虚拟相机、52.76° × 31.18° 视场、15° 动作格点、编号 EgoSphere 和双图 Action JSON
模板。同一组使用同一份 EXP008 权重，每条轨迹重新初始化相机和 EgoSphere，每次决策使用由轨迹种子派生的独立请求种子。
环境单独读取真实目标框和目标球面坐标，用于记录可见率、球面角距离和终止状态。策略请求仅含训练系统提示、
当前 RGB、编号 EgoSphere 和官方目标描述。主动 STOP 且终点可见率达到 80% 才计成功。无效动作结束轨迹。

沿用上文 EXP008 的 vLLM 启动命令。用于采集未变换的旧策略对数概率时，可在服务启动命令显式添加
`--logprobs-mode raw_logprobs`。本机已运行的 vLLM 0.29.0 服务采用相同的默认值。核对服务配置后，
采样命令加 `--confirm-raw-logprobs`，按返回的 token ID 对齐存储逐 token 概率。该值来自温度、top-p 和
其他采样变换之前的 logits。若后续目标函数定义在经过变换的采样分布上，旧策略与新策略都须采用同一变换
重新计算。省略该选项时仅请求实际 token ID，逐步保留冻结旧策略重算所需的完整输入。

以下命令仅选择 `debug10` 中第一条任务。`--max-new-trajectories 1` 先生成首条，完成核验后换成
`--max-new-trajectories 7` 原样续跑。同一输出目录中的已完成轨迹会跳过。清单、策略指纹与实质采样参数
发生变化时使用新的输出目录。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
dataset=/home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV
out="$PWD/outputs/rollouts/EXP009_debug10_first"
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_rl_rollout \
  --dataset "$dataset" --task-list "$dataset/manifests/debug10.json" --limit-tasks 1 \
  --model "$PWD/outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64" \
  --base-url http://127.0.0.1:9016/v1 --output "$out" \
  --group-size 8 --concurrency 2 --max-steps 20 --temperature 0.8 --top-p 1 --seed 42 \
  --confirm-raw-logprobs --max-new-trajectories 1
```

`--task-list` 接受任意含 `split` 与有序 `task_ids` 的 RL 清单，例如 `manifests/train300.json`。
`--group-size` 和 `--concurrency` 可分别设置，服务端的 `--max-num-seqs` 决定同时处理的请求数。
`--limit-tasks` 取清单的前 N 条。`--max-new-trajectories` 限制本次新增的轨迹数。

- `run.json` 固定数据集和清单指纹、基座与 Adapter 文件哈希、后端和依赖版本、采样参数、种子、相机和动作协议。`chat_template.jinja` 保存实际使用的模板。
- `groups/<group-id>/<trajectory-id>/trajectory.json` 保存任务 / 组 / 轨迹 ID、每步观测和执行结果的索引、实际提示与生成 token ID、逐 token 的旧策略对数概率、终止原因和搜索结果。
- 每个轨迹目录中的 `*_rgb.png` 和 `*_egosphere.png` 保存全尺寸观测。`*_request.json.gz` 解压得到实际发送的完整 JSON，包含两个输入 PNG 的 data URL。`*_response.json` 保留服务器原始 JSON。
- `summary.json` 统计组内路径、动作和 token 序列的多样性。`batch-*.json` 记录每批新增轨迹、耗时和并发。

启动静态回放服务后打开 [EXP009 Rollout 回放](http://127.0.0.1:8784/)。页面按任务切换组内轨迹，
逐步查看 RGB、EgoSphere、姿态、动作、可见率及原始请求和响应。

```bash
~/miniconda3/envs/qwen_vl/bin/python -m http.server 8784 --bind 127.0.0.1 --directory "$out"
```

通过 SSH 访问时可用 `ssh -L 8784:127.0.0.1:8784 <主机>` 转发端口。

本机验证仅使用 `train-001989`。首条轨迹的命令耗时 **15.18 秒**，补齐 7 条的双并发命令耗时 **63.16 秒**。
8 条轨迹共 70 次决策、1,155 个实采生成 token，产生 8 种动作序列、7 种姿态序列。
5 条以成功 STOP 结束，2 条遇到无效动作，1 条达到 20 步上限。RTX 5060 Ti 的整卡显存峰值为 **12,176 MiB**，
与采样起点的读数相同。复核从同一全景和各轨迹独立的初始相机、EgoSphere 重放了 71 帧观测，逐步核对实际双图请求、
生成 token ID 和原始对数概率。详细结果保存在本地运行目录的 `validation.json`。

### EXP009 第三阶段 · 离线 Reward 和 Advantage

论文将轨迹奖励定义为 $r=\sum_{t=1}^{T-1}R_{\mathrm{eff}}+R_{\mathrm{term}}$。逐步效率奖励为
$R_{\mathrm{eff}}=\gamma[\operatorname{dist}(V_{t-1},V^*)-\operatorname{dist}(V_t,V^*)]-\eta$。
论文在 STOP 时以 $\operatorname{dist}(V_T,V^*)<\tau$ 判定找到目标，成功奖励为
$R_{\mathrm{base}}+\alpha\cdot\mathrm{IoU}$，失败奖励为 $-R_{\mathrm{pen}}$。论文式 (7) 后的
Advantage 定义为组内减均值再除标准差，未指定标准差的自由度或零方差规则。式 (7) 中的 $\epsilon$
是裁剪参数。[Seek to Segment §4.2](https://arxiv.org/html/2607.02497v1#S4.SS2)

EXP009 用已执行 MOVE 前后与目标框中心的球面角距离，单位为度。默认距离权重为 0.02，
每次 MOVE 扣 0.1 分。主动 STOP 且最终目标框可见率达到 80% 加 5 分，错误 STOP、达到步数上限
或无效动作统一扣 3 分。STOP 和无效动作计入决策步数，步数惩罚按实际执行的 MOVE 计算。
这些数值是本地搜索实验的暂定参数。往返移动的距离奖励相互抵消，各次 MOVE 仍分别扣分。
同组使用总体标准差（`ddof=0`），按 `(Reward − 组均值) / (组标准差 + 1e-8)` 归一化。
组内奖励相等时，Advantage 全部置零。正负由 Reward 与同组均值的关系决定。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
~/miniconda3/envs/qwen_vl/bin/python -B -m evaluation.aprs_rl_reward \
  --rollout outputs/rollouts/EXP009_debug10_first \
  --output outputs/rewards/EXP009_debug10_first
```

以上命令只读 Rollout 的 JSON，在新输出目录写入 `scores.json` 和 `scores.csv`，并逐条打印完整评分。
`--distance-weight`、`--move-penalty`、`--success-reward`、`--failure-reward`、
`--stop-visibility` 可覆盖默认值。JSON 还保存输入 SHA-256、归一化参数及逐组均值和标准差。
程序要求同一任务的整组轨迹齐全。测试命令为
`~/miniconda3/envs/qwen_vl/bin/python -B -m unittest tests.test_aprs_rl_reward`。

首组 8 条轨迹的 Reward 均值为 **2.6814**，总体标准差为 **4.2417**。
最快成功的 `t04` 得 **6.2444**，与其终点距离相同、但多执行一次 MOVE 的 `t03` 得 **6.1444**。
8 次 MOVE 后成功的 `t05` 得 **5.6820**。出现重访并耗尽 20 步的 `t06` 得 **−3.2556**，
两条无效动作终止分别得 **−3.2729** 和 **−1.7556**。后两类即使最终可见率达到 100%，仍按失败终止计分。
距离改善仍可区分同样以失败结束的轨迹。

后续 GRPO 的重要性比率采用与实际行为策略一致的分布。对每个生成 token $y$ 及其提示和生成前缀，
定义 $q_\theta(y)=\operatorname{softmax}(z_\theta/0.8)_y$，其中 $z_\theta$ 是全词表 logits，
`top_p=1.0`。旧策略分母从冻结 EXP008 的 logits 重算，新策略分子采用相同变换。
现有 `raw_logprobs` 来自温度变换前的模型分布。重算需要完整 logits 或等价的全词表归一化，
单独的已采样 token 原始 logprob 无法给出温度变换后的归一化常数。
本阶段只落盘轨迹级 Reward 和 Advantage。

### EXP009 第四阶段 · 单次 GRPO LoRA 更新

使用现有 `EXP009_debug10_first` 的一组 8 条轨迹（70 次决策、1,155 个生成 token）及第三阶段的
`scores.json`。CPU 预检用采样时的 Transformers、tokenizers 和 Pillow 重建实际发送的 RGB、EgoSphere、
处理后的视觉网格及 prompt token IDs，并从原始响应核对实际生成 ID 和结束 token。训练在 `qwen_vl`
环境中使用自带的 PyTorch 和项目锁定的 Transformers、PEFT，加载一份 BF16 基座及三份 EXP008 Rank 64 Adapter。
保留 FP32 LoRA 权重、梯度和 AdamW 状态，前向使用 BF16。关闭 LoRA dropout，并保持非重入梯度检查点开启。
PEFT 切换后显式恢复梯度标记，优化器只持有 Current 参数。

采样服务使用 vLLM 0.29.0 和 `--generation-config vllm`。实际请求使用 temperature 0.8、top-p 1.0，
服务默认 top-k 0、min-p 0、重复惩罚 1、频率和存在惩罚 0。三种策略对全词表 logits 做
`log_softmax(logits / 0.8)`，仅取实际生成 token 的对数概率。Old 和 Reference 权重经逐字节校验一致，
所以共用一次无梯度的重算结果。实际优化概率由本阶段的 Transformers 前向统一计算。归档的 raw logprobs
用于核对 token 对齐和同温度（1.0）的跨后端误差。平均绝对误差大于 0.1 或最大绝对误差大于 1.0 时，
程序在优化器更新前停止。
逐决策明确传入全为 1 的 attention mask，避免 Transformers 4.57 把图像的 MRoPE 位置变化识别为打包序列边界。

逐 token 使用 clipped surrogate 和采样 token 上的非负 KL 估计
`expm1(log p_ref - log p_current) - (log p_ref - log p_current)`。每条轨迹按其生成 token 数取平均，
再对 8 条轨迹等权取平均。每次决策独立前向、反向并累积梯度，含生成 STOP 和无效动作的所有 token。
默认 clip 0.2、KL beta 0.01、学习率 1e-6、AdamW weight decay 0 和微批 1。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ~/miniconda3/envs/qwen_vl/bin/python -B -m training.aprs_grpo_step \
  --rollout outputs/rollouts/EXP009_debug10_first \
  --scores outputs/rewards/EXP009_debug10_first/scores.json \
  --model outputs/training/EXP008_qwen3vl4b_aprs_small_fov_v1_lora_r64 \
  --output outputs/training/EXP009_debug_grpo_masked_step1 \
  --learning-rate 1e-6 --clip 0.2 --beta 0.01
```

输出目录须为新目录。`report.json` 保存各阶段显存、耗时、损失、比率、梯度范数和参数变化。
`frozen_logprobs.pt` 保存冻结策略的生成 token 对数概率。`adapter/current/` 保存一次更新后的调试 Adapter。
回载在同一基座上验证权重指纹和首个决策的概率。临时视觉张量在命令退出时清理。

训练前用 `nvidia-smi` 核对显存。本次检查时 9016 上的 EXP008 服务已经停止。
如需恢复，执行 [EXP008 运行段落中的 vLLM 启动命令](#运行)，它会将原 EXP008 Adapter 注册到 9016。
CPU 单元测试入口为 `~/miniconda3/envs/qwen_vl/bin/python -B -m unittest tests.test_aprs_grpo_step`。

本机仅执行了一次真实 AdamW 更新。该次运行的内部 Ratio 为 1、KL 为 0，梯度范数为 0.57381，
Current 参数变化 L2 范数为 0.01137，基座和两个冻结 Adapter 的参数指纹完全一致，调试 Adapter
保存及回载通过。该次运行耗时 270.41 秒，整卡峰值 12,730 MiB。事后发现该次运行缺少显式 mask，
Transformers 误用了打包序列掩码，因此该次更新只验证了工程链路。其报告、权重和旧概率作为调试记录存放在
`outputs/training/EXP009_debug_grpo_step1`，权重目录标为 `adapter_pre_mask/current/`。

修正后用相同温度 1.0 复核全部 1,155 个 token，Transformers 与 vLLM 归档原始对数概率的平均绝对误差为
0.00664，最大为 0.22336。修正后的概率保存在 `frozen_logprobs_mask_corrected.pt`。在修正后的口径下，
首次调试权重的 Total Loss 约为 −0.0000609，正负 Advantage 两组的平均 logprob 都上升。
`mask_audit.json` 保存前向复核，`mask_gradient_audit.json` 保存修正后整组梯度核验。真实更新次数仍为 1，
修正后的优化器更新尚待验证。修正版整组反向核验的初始 Ratio 为 1、KL 为 0，梯度范数为 0.20629。
Current 前向耗时 41.09 秒、反向耗时 64.49 秒，前向与反向阶段的 PyTorch 已分配显存峰值为 11,326 MiB。

### EXP009 第五阶段 · 在线 GRPO

在线入口从原始 EXP008 启动一份冻结的 BF16 基座，Current、Old 和 Reference 三份 Rank 64 FP32 LoRA、
以及一个 AdamW 优化器在同一训练进程内常驻。每轮把 Current 复制到 Old，在同一个任务上用
Transformers 原生多项式采样取得 8 条独立环境轨迹，再复用第三阶段奖励、组内 Advantage 及第四阶段
逐决策梯度累积。每组调用一次优化器，Reference 始终保持原始 EXP008。训练使用学习率 1e-6、
clip 0.2、KL beta 0.01、weight decay 0、微批 1 及非重入梯度检查点。

每条轨迹最多 20 次决策。推理和训练共用 52.76° × 31.18° 双图输入、15° 动作约束、EXP008
预缩放和 chat template。采样使用显式 attention mask，按 temperature 0.8、top-p 1.0 生成，
从 `generate().scores` 记录实际多项式分布的 logprob。采样在 eval 模式使用每次请求独立动态 KV Cache。
Current/Reference 按归档 token 做教师强制，使用相同温度、关闭 KV Cache、关闭 LoRA dropout。
更新前核对 Current 与行为分布的比率，允许 BF16 cached decode 与整序列计算的有限数值差异。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
dataset=/home/xiaofeng/datasets/APRS/APRS_RL_SmallFOV
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ~/miniconda3/envs/qwen_vl/bin/python -B -m training.aprs_grpo_online \
  --dataset "$dataset" --task-list "$dataset/manifests/train300.json" \
  --epochs 1 --max-optimizer-steps 300 --sampling-batch-size 2 \
  --learning-rate 1e-6 --clip 0.2 --beta 0.01 --checkpoint-interval 25 --archive compact \
  --output outputs/training/EXP009_online_train300
```

每组按清单顺序消费一个任务，`--epochs` 指定清单遍历次数，`--max-optimizer-steps` 是全局步数上限。
同一输出目录用原命令加 `--resume`，从最新完整 checkpoint 的任务游标继续。Checkpoint 原子发布，
包含 Current Adapter、AdamW 状态、Python、NumPy 和 PyTorch 的随机数状态及全局 step。
恢复时可调整总训练上限和 checkpoint 间隔。若上次中断在两个 checkpoint 之间，按保存的游标补跑，
新轮次重新写入对应 step 的指标。每次运行的最后一组也会保存 checkpoint。

`metrics/step-*.json` 与终端同步记录奖励、成功和发现率、决策步数、重访率、Advantage、Loss、Ratio、
Clip Fraction、梯度范数、耗时及峰值显存。`rollouts/*/group.json` 包含轨迹、生成 ID 和实际采样概率。
`--archive compact` 只归档组 JSON 和提示摘要。`full` 另存逐决策双图和完整请求，`debug` 再记录
每组采样前与更新后的 Adapter 指纹。训练组间复用基座和优化器。

工程验证使用同一入口，把清单改为 `debug10.json`，指定 `--limit-tasks 2 --epochs 1
--max-optimizer-steps 2 --sampling-batch-size 2 --checkpoint-interval 1 --archive debug`，
输出到 `outputs/training/EXP009_online_debug2`。正式运行从原始 EXP008 开始，并使用独立输出目录。

本机验证在同一进程完成 `train-001989` 和 `train-000440` 两组，共 16 条轨迹、161 次决策和
2,619 个生成 token，执行了两次 AdamW 更新。首组 Old 的指纹等于原始 EXP008，第二组 Old 等于
第一组更新后的 Current。两组成功率分别为 7/8 和 5/8，更新前 Ratio 均值分别为 0.99980 和 1.00068。
RTX 5060 Ti 整卡峰值为 13,164 MiB，PyTorch 预留峰值为 12.33 GiB，两组总耗时 567.33 秒。

同一首条任务的参考对比中，Transformers 原生 batch 2 的 Rollout 为 86 次决策 / 120.69 秒，约 0.71 次/秒。
历史 vLLM 采样为 70 次 / 68.43 秒，约 1.02 次/秒。两次随机采样形成的轨迹不同。
保存两个 checkpoint 后，以相同的全局步数上限恢复第二个 checkpoint，核对 Current、AdamW 计数与动量、
随机数状态和任务游标。恢复核验未追加采样或更新。完整结果保存在调试目录的 `validation.json`。

### EXP009 第229步阶段性评测

训练状态为 `stopped_backend_mismatch`，消费230组、229次更新、跳过1组，注册记录明确为
`training_completed=false`。CPU已验证504个FP32 LoRA张量、132,120,576个参数、AdamW步数和
Current权重指纹，完整BF16基座和Adapter加载通过。阶段性模型注册目录为
`outputs/evaluation/aprs-test/EXP009_stage229_model`，以符号链接引用原Checkpoint。

229次更新的行为KL均值0.000487、最大0.002795，Clip Fraction均值0.538%、最大3.027%，
有效样本比例均值99.905%、最低99.528%，梯度范数均值0.22424，范围0.07538–0.94904。
首25步至末25步，行为KL均值由0.000315升到0.000688，Clip Fraction由0.254%升到0.783%。
第231组后端概率最大误差1.280677超过1.0，平均误差0.007833。详细统计存于注册目录的
`registration.json` 和 `training_metrics.csv`。

准备与CPU加载命令为 `python -B -m evaluation.aprs_exp009 prepare` 和
`python -B -m evaluation.aprs_exp009 check-load`，均在qwen_vl环境中执行。

使用EXP008原部署参数，将LoRA路径设为
`$PWD/outputs/training/EXP009_fixed_rollout_train300/checkpoint-00000229-group-000230/adapter/current`，
服务注册参数设为 `--lora-modules "aprs-exp009-stage229=$adapter"`，端口9016，BF16、2048上下文、
显存比例0.82、max-num-seqs 2及原双图模板保持原配置。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B -m evaluation.aprs_exp009 evaluate
~/miniconda3/envs/qwen_vl/bin/python -m http.server 8785 --bind 127.0.0.1 \
  --directory outputs/evaluation/aprs-test/EXP009_stage229_test200
```

评测使用EXP008固定200条任务及顺序、温度0、top-p 1、64个输出token、最多20次决策、并发2和原相机。
回放地址为 [EXP009阶段性回放](http://127.0.0.1:8785/)。评测完成后执行
`python -B -m evaluation.aprs_exp009 compare --exp011 outputs/evaluation/aprs-test/EXP011_cloud_test200_c8`。
EXP011 c8已有完整200条，c4只有41条。c8与EXP008任务顺序及共同协议字段完全一致，EXP011采用云端后端。
配对报告输出 `EXP009_stage229_test200/comparison/paired.json` 与 `paired.csv`，覆盖SR_search、TDR、
SPL_search、重访率、往返振荡率和错误STOP率及两两成败。振荡沿用A→B→A定义，分母为
各轨迹 `max(MOVE次数−1,0)` 之和。配对要求三组200条均完整且任务、协议一致。

### EXP009 正式安排 · 固定 Rollout GRPO

正式实验使用已经生成的 `outputs/rollouts/EXP009_train300` 和第三阶段的
`outputs/rewards/EXP009_train300/scores.json`。归档包含 300 个任务组、2,400 条轨迹和 25,607 次决策，
约占 54 GiB。成功轨迹 772 条（32.17%），混合组 238 个、全失败组 60 个、全成功组 2 个。
固定模式与在线模式使用独立训练入口和输出目录。

Current、Old 和 Reference 都从原始 EXP008 初始化。Old 和 Reference 全程固定为 EXP008。
训练按归档顺序处理完整任务组，复用原双图预处理、显式 attention mask、Teacher Forcing、逐决策梯度累积
和 AdamW。每条轨迹内对生成 token 取平均、组内轨迹等权。每个有效组只用冻结 EXP008 计算一份
`softmax(logits / 0.8)` 的逐 token 对数概率，由 Old 和 Reference 共用，缓存于输出目录。
用同温度 1.0 重算的结果与 vLLM 的归档 raw logprobs 比较，平均绝对误差须 ≤0.1，最大绝对误差须 ≤1.0。
归档 raw logprobs 只用于该检查。临时视觉输入每次只重建当前组，处理完毕即清理。

固定模式记录 Current/行为策略 Ratio 的均值、范围和加权 P05/P50/P95、Clip Fraction、
行为策略到 Current 的 KL 估计和有效样本比例。令 `r = p_current / p_old`，KL 使用行为样本上的
`mean(r - 1 - log(r))`，有效样本比例为 `mean(r)^2 / mean(r^2)`。两项均沿用轨迹等权、轨迹内
token 等权的聚合规则。默认当 KL 大于 0.02、Clip Fraction 大于 25% 或有效样本比例低于 80% 时，
对当前组停止在优化器更新前并保存最近安全状态。完整 Ratio 分布保存在 `metrics/group-*.json`。
阈值通过训练命令配置并写进运行计划，续训沿用原计划。停下来的组仍是 checkpoint 的下一组。

奖励方差为零的 `train-005656-g0001` 跳过输入重建和 AdamW 更新。任务组游标、跳过数与真实 optimizer
steps 分开保存。每 25 次真实更新保存一次 checkpoint，完成或受保护停止时也保存。若遍历完整归档且未提前
触发保护，最多更新 299 次。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ~/miniconda3/envs/qwen_vl/bin/python -B -m training.aprs_grpo_fixed \
  --rollout outputs/rollouts/EXP009_train300 \
  --scores outputs/rewards/EXP009_train300/scores.json \
  --output outputs/training/EXP009_fixed_rollout_train300 \
  --learning-rate 1e-6 --clip 0.2 --beta 0.01 --checkpoint-interval 25 \
  --max-behavior-kl 0.02 --max-clip-fraction 0.25 --min-effective-sample-fraction 0.80
```

原命令加 `--resume` 从最新 checkpoint 恢复 Current、AdamW、随机数状态和独立组游标。
可用 `--max-optimizer-steps` 设置全局真实更新上限。变更超参数或保护阈值时使用独立的输出目录。
`--check-only` 在 CPU 核对归档、评分和原始策略文件指纹，不启动训练。
本次在 CPU 完成全归档审计和首组 71 次决策、1,160 个生成 token 的输入重建，训练核心沿用第四阶段的
GPU 单步验证。本阶段只交付固定训练入口与测试。

## EXP010 · 全黑 EgoSphere 消融

基线是 `outputs/evaluation/aprs-test/EXP008_smallfov_test200`。原闭环使用
`python -m evaluation.aprs_test benchmark`，数据目录为 `APRS_Test_SmallFOV`，任务 ID 来自
`APRS_Test_SmallFOV_200/sampling.json` 的有序 `task_ids`，并发 2，服务地址为
`http://127.0.0.1:9016/v1`。EXP010 直接读取原运行 `manifest.json` 的 200 条任务及顺序，
并在推理前核对数据、图像、Adapter 和模板指纹以及客户端推理设置。原组完成 200 条，
SR_search 28.0%（56/200），TDR 33.5%（67/200）。

沿用上文 EXP008 的 vLLM 启动命令和 `aprs-exp008`（Qwen3-VL-4B-Instruct + EXP008 Rank 64 LoRA），
BF16、服务随机种子 42、双请求并发。客户端沿用官方初始姿态、52.76° × 31.18° FOV、
15° 动作格点、最多 20 次决策、temperature 0、top_p 1、max_tokens 64、120 秒超时和最多 3 次 API 尝试。
每次请求在双图编码前把第二张图替换为 1920 × 960 的纯黑 RGB，沿用原图像预算处理。第一张图仍是当前 RGB，
文本和图像顺序沿用原协议。回放中的 EgoSphere 是环境正常更新并保存的真实记忆，覆盖率与评分也来自环境轨迹。

确认 EXP008 服务运行后，手动运行正式 200 条消融。原命令可续跑未评分任务。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B -m evaluation.aprs_egosphere_ablation run
```

冒烟入口为同一命令的 `smoke` 模式，取基线顺序的前 3 条，输出到
`outputs/evaluation/aprs-test/EXP010_smallfov_smoke3_black_egosphere`。正式实验输出到
`outputs/evaluation/aprs-test/EXP010_smallfov_test200_black_egosphere`，全部评分后生成
`paired_comparison.json` 和 `paired_comparison.csv`。JSON 保存两组指标、消融减基线的差值和四类配对结果计数。
CSV 按基线顺序每条任务一行。可用同一命令的 `compare` 模式离线重算正式对比，无需模型服务。
两组按同一个任务 ID 和任务元数据配对，技术错误或未完成任务须补齐后才生成正式对比。

### 配对指标口径

- **SR_search / TDR**。SR_search 是主动 STOP 且终点目标框可见率达到 80% 的任务比例。TDR 是任一观测达到
  同一可见率的任务比例，含初始帧以及最后一次 MOVE 后的帧。这里衡量搜索阶段。
- **平均搜索步数 / 成功平均步数**。分别按全部任务和各组各自的成功任务计算决策数均值。计入 STOP，最后一次
  无效决策也计入步数。
- **重复探索率**。累加每次 MOVE 后视锥内已覆盖的 ERP 像素数，再除以 MOVE 后视锥像素数之和。初始帧参与
  建立覆盖历史。另报精确姿态重访率，即回到任一先前姿态的 MOVE 次数除以 MOVE 总数。
- **相机往返振荡**。滑动检查三个连续的实际观测姿态 A→B→A，A 与 B 必须不同。比较 yaw 时按 360° 回绕，
  yaw 和 pitch 各用 1e-7° 容差。A→B→A→B 计两次。报告总次数和每任务平均次数。
- **最终空间覆盖率**。每个任务最终已观测的 ERP 像素比例，再按任务取平均。
- **错误 STOP 率**。主动 STOP 时终点可见率低于 80% 的任务数除以全部任务数。另报以主动 STOP 任务数为分母的
  条件错误率。分母为零的指标记为 `null`。
- **配对成功结果**。按 SR_search 判定双方均成功、仅基线成功、仅消融成功和双方均失败。新增指标依赖已有观测
  姿态、像素覆盖记录和结束状态，两组都可离线计算。

## EXP012 · SmallFOV Train_v3 BF16 LoRA

EXP012 从同一 Qwen3-VL-4B 基座独立训练，使用 V3 的 253 条轨迹、251 张全景、1,392 个样本。
`aprs_small_fov_v3_lora` 继承 EXP008 的协议，注册为 EXP012 / v3；支持原有模型与数据路径环境变量。
本地解析后的配置与服务器存档除三个路径字段外完全一致。下载的原始配置和 Adapter 不改写。

离线注册命令（不加载基座模型、不访问推理服务）：

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_exp012 prepare
```

该命令核对训练完成状态、独立重载验证、全部基座文件指纹、本地 V3 与服务器训练清单、
504 个 LoRA 张量的完整性及有限值，以及固定 Test200 与 EXP008 的顺序。
本地部署副本位于 `outputs/evaluation/aprs-test/EXP012_model`，仅在副本中映射绝对路径，权重引用原文件。

终端一沿用 EXP008 的本地 vLLM 参数启动服务（9016 端口需空闲）：

```bash
cd /home/xiaofeng/workspace/APRS_Lab
base=/home/xiaofeng/models/Qwen3-VL-4B-Instruct
adapter="$PWD/outputs/evaluation/aprs-test/EXP012_model/final_adapter"
env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/qwen_vl/bin/vllm serve "$base" \
  --host 127.0.0.1 --port 9016 --served-model-name Qwen3-VL-4B-Instruct \
  --dtype bfloat16 --seed 42 --max-model-len 2048 --enforce-eager \
  --gpu-memory-utilization 0.82 --max-num-seqs 2 --generation-config vllm \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":2,"video":0}' --enable-lora --max-lora-rank 64 \
  --lora-modules "aprs-exp012=$adapter"
```

终端二正式评测，原样重跑可从任务边界续测。程序复用 EXP008 的闭环入口，保持原 Prompt、
RGB/编号 EgoSphere 双图顺序、图像预缩放和编码、温度 0、top-p 1、64 输出 token、
52.76°×31.18° FOV、15° 动作格点、最多 20 次决策、STOP 与搜索评分规则，任务并发为 2。
固定任务来自 `APRS_Test_SmallFOV_200/sampling.json`，全景及任务内容仍从原完整测试集校验加载。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_exp012 evaluate
```

独立输出目录为 `outputs/evaluation/aprs-test/EXP012_smallfov_test200`；内部轨迹目录沿用评测器的
`exp008/` 命名，运行清单中的 Adapter 路径、SHA-256 和模型注册明确指向 EXP012。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
~/miniconda3/envs/qwen_vl/bin/python -m http.server 8786 --bind 127.0.0.1 \
  --directory outputs/evaluation/aprs-test/EXP012_smallfov_test200
```

打开 [EXP012 网页回放](http://127.0.0.1:8786/)。评测完成后离线对比：

```bash
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -m evaluation.aprs_exp012 compare
```

输出本次评测目录下 `comparison/paired.json` 和 `paired.csv`，比较 EXP008、EXP009 stage229、
EXP011 cloud c8 和 EXP012；强制核对任务顺序、元数据及共同评测协议，要求四组轨迹完整。
EXP009 是未完成训练的阶段模型，EXP011 为云端后端；比较结果不能当作纯数据量因果效应。

### SFT V1 / V2 / V3 离线规模分析

`tools.report_aprs_sft_scaling` 仅读取 EXP008、EXP011、EXP012 的冻结训练数据、训练产物和固定 Test200 轨迹，
重新核验评分，生成分类指标、McNemar 检验、配对 Bootstrap、边际收益、失败诊断及组会图表。
不调用模型或服务，绘图复用项目 `.deps` 中已有依赖。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
  ~/miniconda3/envs/qwen_vl/bin/python -m tools.report_aprs_sft_scaling
```

产物保存在独立的 `outputs/analysis/APRS_SFT_scaling_v1_v2_v3/`，入口为 `REPORT.md` 和
`MEETING_NOTES.md`；逐任务统计和源文件指纹只保存在本地。旧阶段报告不受影响。

### SmallFOV 固定 Test400

`python -m data_builder.aprs_small_fov_test_expand` 从既有 Test200 独立复制，
从同一官方 Test 几何合格清单中排除原任务及等价重复，再以种子42简单无放回新增200条。
输出默认位于 `/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400`，已有目录会拒绝覆盖。
构建只做 CPU 数据检查；原200条完整记录及初始姿态不变，同时检查 Train_v1/v2/v3 泄漏。
数据集内 `REPORT.md`、`construction/validation.json`、`SHA256SUMS.json` 保存构建和校验证据。

后续闭环使用 `evaluation.aprs_test benchmark --dataset <Test400> --task-list <Test400>/subsets/all_400.json`
并指定独立 `--output` 以及各模型的 `--model`、服务地址等参数。
`subsets/original_200.json` 和 `subsets/additional_200.json` 可用于分子集评测，
`task_sources.json` 可用于合并评测后按来源统计。构建本身不启动模型或评测。

### Test400 轻量闭环与按需 CPU 回放

新 APRS 闭环默认只保存 JSON，RGB/EgoSphere 仍按原顺序在内存投影、更新并传给原推理编码器，
不落盘过程 PNG、目标参考图或全景副本。`--save-images` 保留完整图片调试模式。
旧 manifest 没有 `storage_mode` 时沿用原完整模式；同一新输出目录须保持存储参数一致。
任务成功提交及失败重试规则不变：已提交任务跳过，未评分任务从原始姿态重试，attempt 记录保留。

`trajectory.json` 保存源全景身份/哈希、官方目标标注、初始姿态、每步原始响应与诊断、
解析动作、执行动作、前后绝对姿态、覆盖/目标状态、终止原因、耗时和像素哈希。
`manifest.json` 记录投影和记忆规则、动作空间、版本/代码指纹、相机、图像预算、数据集及权重指纹。
PNG 路径是回放服务的虚拟 URL。回放使用同一个 `Frames`、`projection.py`、`EgoSphere`，
逐任务按历史观测次序重建，内存只保留一个任务的记忆和当前帧，后退时重放前缀。
网页提供播放/暂停、前后一步及步骤选择；不会调用模型或写入实验目录。
旧完整图片优先直接读取，旧 HTML 在服务端内存中更新，历史文件保持原样。
完整回放依赖 manifest 指定数据集中的原始全景仍可访问且指纹相同；新轨迹像素哈希不一致时拒绝生成误导图像。

本地部署视图已准备于 `outputs/deployment/Test400_models/`，只映射云端路径，权重使用原文件软链接。
迁移主机后可用 `PYTHONPATH=.deps ~/miniconda3/envs/qwen_vl/bin/python -m tools.prepare_aprs_eval_model` 重建。
训练目录、训练配置及权重均不修改。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
# 终端一：每次仅选一个；该模型评测完成后停止服务，再切换下一模型。
bash tools/aprs_test400.sh serve EXP008
bash tools/aprs_test400.sh serve EXP011
bash tools/aprs_test400.sh serve EXP012

# 终端二：运行与当前服务对应的一条。中断后原样重跑就是断点续测。
bash tools/aprs_test400.sh evaluate EXP008
bash tools/aprs_test400.sh evaluate EXP011
bash tools/aprs_test400.sh evaluate EXP012

# 只检查本地数据与模型文件、不连接服务：evaluate EXP008 --check-only（其他模型同理）。
# 可选图片调试：evaluate EXP008 --save-images --output outputs/evaluation/aprs-test/EXP008_test400_debug

# 新回放；不再使用普通 python -m http.server 访问轻量结果。
bash tools/aprs_test400.sh replay EXP008  # http://127.0.0.1:8780
bash tools/aprs_test400.sh replay EXP011  # http://127.0.0.1:8781
bash tools/aprs_test400.sh replay EXP012  # http://127.0.0.1:8782

# 每条命令同时输出 original_200、additional_200、all_400 指标，以及待评分数量。
bash tools/aprs_test400.sh stats EXP008
bash tools/aprs_test400.sh stats EXP011
bash tools/aprs_test400.sh stats EXP012
```

包装脚本固定 SmallFOV 协议、Test400 任务顺序、温度0、top-p1、64生成token、20决策，默认并发8；
三个 Adapter 使用各自服务别名，启动评测前核对服务基座/Adapter 路径与权重文件指纹。
完整底层命令见 `tools/aprs_test400.sh`；结果分别写入
`outputs/evaluation/aprs-test/EXP008_smallfov_test400_c8_lightweight`（另两模型替换实验号）。
回放原历史结果可用 `python -m evaluation.aprs_replay serve --directory <已有结果目录> --port 8780`。

CPU 回归入口：`python -m evaluation.aprs_replay validate --directories <Test200目录...> --limit 6 --report <新报告路径>`；
`--limit 0` 检查全部任务。默认选最长/最短、高纬度、跨接缝及不同终止原因任务。
存储估算入口：`python -m tools.estimate_aprs_storage`；按现存600条JSON扩展新字段、保留attempt与最终两份记录，
考虑4KiB文件/目录分配块，外推三个400任务运行；不含已有模型及Test400数据，不含无限失败重试。
本次验证和估算产物位于 `outputs/analysis/lightweight_replay_validation/`。

Test400 可用 `APRS_CONCURRENCY=4 bash tools/aprs_test400.sh serve EXP008` 将服务序列上限设为4，
并用 `APRS_CONCURRENCY=4 bash tools/aprs_test400.sh evaluate EXP008` 将客户端任务并发设为4；
默认现为8。服务端和客户端须分别配置，修改服务序列上限需要先停止原服务再启动。
建议先用固定20条任务，在独立输出目录比较2和4并发的总耗时、推理耗时、错误/超时与显存峰值，
再固定三个模型的正式并发。benchmark 将并发写入manifest，不允许在原正式目录中直接改并发续跑。
服务显存预算保持0.82；nvidia-smi显示的是已分配显存，不能仅凭剩余显存判断批量预填充峰值是否安全。

### 固定服务上限10的并发梯度测速

`APRS_CONCURRENCY` 支持1至10；默认现为8。为比较客户端2/4/6/8/10并发，
先停止原模型服务，再用 `APRS_CONCURRENCY=10 bash tools/aprs_test400.sh serve EXP008` 启动同一服务。
保持服务、Adapter、BF16、图像预算及0.82显存预算固定，不在档位之间重启。

```bash
PYTHONPATH=.deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  ~/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_concurrency_sweep \
  --output outputs/analysis/test400_concurrency/sweep_NEW_TIMESTAMP
```

工具校验冻结all_400前20条、服务Adapter身份和上限10，独立预热2条后顺序测试。
各档使用新目录、精确进程墙钟计时与1秒GPU/CPU/服务请求采样，不能在既有档位目录续跑测速。
results.json/csv、REPORT.md、recommendation.json 保存汇总；逐档保留模型原始动作、请求耗时、
完成与提示token计数、API重试和GPU采样；服务启动日志应单独保存在同一测速根目录。

重点比较端到端决策吞吐、输出token吞吐、总耗时和请求延迟。单请求延迟通常随并发升高，
不能以“单步时间不再变化”作为唯一极限判据。闭环动作可能变化，实际决策数/token数需同时列出；
20任务在高并发下有明显尾部效应，本测试只能确定当前配置和样本的最佳观察档位，不能证明硬件绝对上限。
新测试根目录与之前EXP008_c2_probe20、EXP008_c4_probe20独立；没有改写历史结果。

正式评测已选定默认8并发。包装脚本输出按并发隔离：
`outputs/evaluation/aprs-test/EXP008_smallfov_test400_c8_lightweight`（EXP011/EXP012替换实验号）。
原2并发目录 `EXP008_smallfov_test400_lightweight` 的5条记录保留，不混入新8并发运行；
原目录如需续跑，显式指定 `APRS_CONCURRENCY=2` 和该旧 `--output`。
本轮并发测速数据、probe、图表和画布已按用户要求清理，代码工具保留。
后续如需重新测速，工具默认直接从冻结all_400清单取前20条，不依赖已删除的临时清单。

正式8并发沿用本轮测速的部署方式：服务上限10、客户端并发8。
即 `APRS_CONCURRENCY=10 bash tools/aprs_test400.sh serve EXP008`，
另一个终端 `APRS_CONCURRENCY=8 bash tools/aprs_test400.sh evaluate EXP008`。
三个模型依次运行，每次先停止上一模型服务。8并发的新正式目录与旧2并发结果严格分开。

## EXP013 · SmallFOV Train_v4 BF16 LoRA

`aprs_small_fov_v4_lora` 完整继承 EXP012，仅更新数据集和实验输出目录。
V4 含 402 张全景、404 条轨迹、2,184 个单步样本；从原始 4B 基座独立训练，共 819 次优化器更新。
本地/算家云启动、断点续训、最终 Adapter 验证及数据审计记录见 [EXP013 准备说明](training/EXP013.md)。

## APRS Action Reasoning Smoke v1

50组现有保留 EgoSphere 历史状态，每组4个5°步进相对PT动作；提供原历史图与候选视野轮廓图两版输入，共100条编号答案记录。标签按球面新观测面积比例计算，约束候选分差，并用1920×960掩码重算验证；本轮仅构建和验证数据，不训练或评测模型。

构建、验证及可视化检查入口见 [使用说明](tools/action_reasoning_smoke_viewer/README.md)。本地输出为 `datasets/APRS_Action_Reasoning_Smoke_v1/`；沿用 `APRS_Spherical_Bench_v1` 的50张保留全景及训练排除范围。

## APRS Action Reasoning Smoke v2

v1保留不变。v2含50个等幅四向动作状态及50对历史状态对照，两类均提供无候选轮廓和有候选轮廓输入，共300条。每对对照固定原全景、初始坐标系、当前姿态、候选顺序与问题文本，仅改变历史轨迹并使最优动作翻转；通过同问题轮换赢家平衡答案，并审计不看图的策略。构建、验证和可视化命令见 [v2使用说明](tools/action_reasoning_smoke_viewer/README.md#v2等幅方向选择与历史状态对照)。本轮不训练、不评测模型。

## APRS 基础空间诊断集

`APRS_Spatial_Foundations_Smoke_v1` 复用动作v2的100个历史状态，含50条单区域已观测/未观测判断及50条双区域未观测内容比较，答案各25/25。标签来自球面观测掩码，使用纯度、分差及高分辨率复算排除模糊样本；相同框在不同历史中的答案匹配翻转，控制区域位置和大小捷径。复用现有查看器，命令见 [使用说明](tools/action_reasoning_smoke_viewer/README.md#基础空间诊断aprs-spatial-foundations-smoke-v1)。本轮仅构建与验证，不训练、不评测模型。

### 空间增强 SFT 数据 APRS_Spatial_SFT_v1

`APRS_Spatial_SFT_v1` 含1000条训练及200条独立验证，覆盖单区域观测判断、双区域未观测比例比较、单动作五档探索收益预测和四候选探索决策。沿用实机FOV、EgoSphere坐标及球面面积标签；按原始全景隔离已有评测/搜索测试与训练/验证，采用历史对照平衡答案并审计无图捷径。提供现有Qwen3-VL SFT格式、全量几何/预处理验证和可筛选查看器，详见[构建与验证说明](tools/action_reasoning_smoke_viewer/README.md#空间增强训练数据-aprs_spatial_sft_v1)。本轮未训练、未评测模型，正式数据仅保存在本地。


### Qwen4-Max · 清洗后 Train 五任务闭环搜索

`evaluation.aprs_qwen4_search` 从清洗后的 `APRS_SFT_SmallFOV` 总目录中，按任务 ID 排序，
使用随机种子 42 从有已发布人工轨迹的候选中抽取五条。模型与人工使用同一原始目标描述、目标框和起始姿态。
Qwen4-Max 沿用 Token Plan 接口和 APRS 双图尺寸预算。每次只发送当前 RGB、累积观测的编号 EgoSphere
和目标描述，要求依次给出场景、线索、位置推测和动作理由，再给出单一动作。
模型最多决策 20 次，移动使用 5° 格点，主动 STOP 且终点目标框可见率至少 80% 才计成功。
人工使用原始发布轨迹，保留原动作格点和辅助标注状态。

```bash
OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/qwen_vl/bin/python -B -m evaluation.aprs_qwen4_search
```

可先加 `--prepare-only` 生成抽样清单和人工基线。每条模型轨迹在同一输出目录中只启动一次，
已启动的任务在后续调用时跳过。单步 API 请求也不重试。技术错误保留在轨迹中，汇总单列 API 异常。
默认输出在 `outputs/evaluation/aprs-qwen4-search/train5-seed42`，其中 `summary.json` 含逐任务配对指标，
`summary.csv` 含两组汇总。直接打开该目录的 `index.html` 可逐步对照两条轨迹。
