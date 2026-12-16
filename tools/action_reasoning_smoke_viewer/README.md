# APRS Action Reasoning Smoke v1

使用现有 `qwen_vl` 环境，不安装或更改依赖：

```bash
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.action_reasoning_smoke
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_action_reasoning_smoke
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_action_reasoning_smoke tests.test_action_spatial_smoke tests.test_spatial_smoke_geometry
~/miniconda3/envs/qwen_vl/bin/python -m tools.action_reasoning_smoke_viewer --port 8768
```

打开 <http://127.0.0.1:8768/>，逐组查看两种真实输入；展开离线检查可查看4个候选的得分、完整视野掩码、历史掩码、标签与轨迹。

默认输出 `datasets/APRS_Action_Reasoning_Smoke_v1`，50组、每组两个输入，共100条 ShareGPT 记录。`plain.jsonl` 和 `candidate_fov.jsonl` 按行配对，每条只输入一张历史图，答案为编号1–4。`all.jsonl` 合并两种版本，不能将配对版本拆成训练/评测两部分。数据、掩码及验证报告只保存在本地。

构建器通过 `--reserved` 读取已有 `APRS_Spherical_Bench_v1` 的50张保留全景及历史状态，原样复制历史图和掩码，保持原保留范围。`--output` 指定空输出目录，拒绝覆盖非空目录。验证器和查看器支持 `--dataset`。

动作是相对 `[delta_pan,delta_tilt]`，5°步进，pan范围±50°、tilt范围±30°，排除零动作且最终tilt必须在±90°内。得分为 `area(next_view & ~history) / area(next_view)`，复用球面投影与ERP行球面面积权重。480×240标签掩码上所有候选两两相差≥0.10，第一名与第二名相差≥0.15；验证时在1920×960重新投影全部历史及候选，要求标签稳定且分差分别≥0.08和≥0.13。选项编号分布13/13/12/12。

视野轮廓使用1920×960的完整球面投影，横向周期处理接缝，不使用简单ERP矩形；颜色和编号固定，不含得分、优胜提示或未来RGB。掩码边界存在栅格近似；历史保留记录的未知预训练来源和同场景关联限制仍适用。此工具不训练、不运行模型评测。

## 本地 Base 4B 评测

```bash
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_smoke --smoke-only
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_smoke
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_action_reasoning_evaluation
```

默认输出 `outputs/evaluation/action_reasoning_smoke_v1/base4b/`，与数据集隔离。首条命令只跑状态003、004的两个版本，共4条；要求全部返回有效编号。第二条命令核对配置和数据指纹，复用烟测记录并继续其余96条。也可只运行第二条，内部同样先过烟测再进入正式阶段。使用本地原始Base权重，无Adapter、BF16、贪心解码、64新token、既有65536–737280图像像素预算，默认batch=2；参数变化需另选 `--output`。

评分仅接受去除首尾空白后的单个编号1–4。准确率和有效输出率以每组50条为分母；新观测比例取所选候选的球面面积加权标签，最优差距为最优比例减所选比例。无效输出所选比例记0，同时报告仅有效输出的均值。随机基线提供精确均匀选择期望及seed42单次结果；最大幅度基线按PT向量欧氏长度选择，并列取最小编号，50组的选择用于两种输入。

保存 `run.json`（数据与模型SHA-256、环境和配置）、`smoke.json`、`samples/*.json`（实际提示、图像路径、原始回复、评分）、`summary.json`、`paired_results.json/csv`、`baseline_results.json`、`REPORT.md` 和 `integrity.json`。恢复运行会重新核对保存的回复与评分；评测前后核对整个数据目录的内容指纹，不修改数据、不训练模型。
