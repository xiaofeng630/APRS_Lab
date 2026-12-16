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

## v2：等幅方向选择与历史状态对照

保留 v1，新增独立输出 `datasets/APRS_Action_Reasoning_Smoke_v2/`：

```bash
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.action_reasoning_v2
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_action_reasoning_v2
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_action_reasoning_v2
~/miniconda3/envs/qwen_vl/bin/python -m tools.action_reasoning_smoke_viewer \
  --dataset datasets/APRS_Action_Reasoning_Smoke_v2 --port 8769
```

打开 <http://127.0.0.1:8769/>。查看器兼容 v1/v2，按清单动态显示数量，可筛选任务；历史对照可并排查看两个状态、切换有/无轮廓，并跳转到配对状态。离线面板展示两边标签和轨迹。问题区展示 v2 的实际问题文本。

- `direction_selection`：50个状态，每个状态4个等幅候选，方向为右、左、上、下。两个图像版本共100条。
- `history_control`：50对、100个状态。每对使用同一个全景文件、初始姿态和ERP坐标系、当前姿态、顺序相同的候选动作，两版问题文本分别逐字一致；只有历史观测轨迹改变，最优选项必须翻转。两版共200条。

`plain.jsonl` 和 `candidate_fov.jsonl` 各150条，按 `manifest.json` 的 `row` 对应；`all.jsonl` 为300条。另提供每个任务/版本的四个子集文件。`pairs.json` 保存50对关系，metadata中的 `mate_id` 指向另一状态。图片仍为1920×960，候选轮廓复用 v1 球面绘制函数，方向为正pan向右、正tilt向上。

候选保持5°步进，PT命令向量欧氏长度为25°或30°，四个选项完全相同；这与 v1 的“最大转动幅度”基线口径一致。非零俯仰下，相同pan与tilt命令的球面视线位移不一定相同；不同赢家共享完全相同的问题文本，以阻断仅依赖姿态/轴向的策略。历史包含8次观测，通过7个合法相对PT动作连接，执行移动期间不额外采集帧。轨迹访问其他候选方向附近（5°抖动），返回共同当前姿态。复用干净网格历史图，不绘制轨迹序号。

赢家与第二名得分差在480×240掩码上至少0.15，1920×960重算至少0.13；只要求唯一、分离的赢家，其他选项允许同分。验证器重算全部150个历史及600个候选的两种分辨率掩码，核对所有300条输入和全部轮廓，另外从原始全景重新渲染8个历史（含3对完整对照）。

答案选项和方向在50个方向状态中各为12/13次，在100个对照状态中各25次。问题完全相同的上下文中轮换赢家，不将上下文或历史编号写入问题；最终打乱行序，状态ID随机生成。`shortcut_audit.json` 检查固定编号、固定方向、最大幅度、偏好pan/tilt、靠近初始pan等规则，并计算按完整问题分组的多数标签上限（允许使用标签选择最有利答案，仍不看图）。此上限比列出的规则更强，但不是未知场景泛化结论；路径、ID、标签、掩码和元数据均不作为模型文字输入。

沿用原50张保留全景和训练排除清单。`manifest.json` 保存 v1 的全部文件SHA-256，构建及验证均检查其保持不变；v2本轮不训练、不运行模型评测。正式产物仅保存在本地，代码和文档按项目规则提交。后续划分数据时，同一历史对、同一文字上下文和同一原全景必须放在同一侧。

## v2本地 Base 4B 评测

```bash
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_v2 --smoke-only
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_v2
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_action_reasoning_v2_evaluation
```

默认输出 `outputs/evaluation/action_reasoning_smoke_v2/base4b/`。先跑8条烟测，覆盖两类任务、两种标注条件，包含一对完整历史状态对照，要求全部返回有效编号；恢复时复用这些记录并继续其余292条，也可直接运行第二条命令按两阶段执行。烟测仅验证管线，不以模型准确率作为通过条件。

程序核对 v1 的 `outputs/evaluation/action_reasoning_smoke_v1/base4b/run.json`：原始Base权重SHA-256、无Adapter、GPU、CUDA BF16、贪心解码、64新token、batch=2、8线程、65536–737280图像预算、Torch/Transformers版本以及严格单编号解析口径均须相同。保持相同模型加载、聊天模板和图像预处理。不允许通过参数改变这次推理配置；可用 `--output` 写入独立新目录。

`summary.json` 按 `direction_selection/plain`、`direction_selection/candidate_fov`（各50条）、`history_control/plain`、`history_control/candidate_fov`（各100条）分别报告准确率、有效输出率、平均所选新观测比例及平均最优收益差距。无效回复与v1一致，准确率记失败、所选收益记0，并另报仅有效输出的均值。

历史指标在每种标注条件下以全部50对为分母：成对正确率要求两条均正确；决策改变率要求两条均有效且选项不同；正确决策改变率要求已改变且两条均正确。由于标准答案每对都不同，成对正确率与正确改变/全部对数必然相等。额外提供 `correct_among_changed_rate`（正确改变数/已改变对数），避免分母歧义；没有改变时该条件比例为null。

保存 `run.json`（包括v1配置指纹与匹配结果）、`smoke.json`、`samples/*.json`（实际输入、原始回复和逐条评分）、`sample_scores.csv`、`summary.json`、`history_pairs.json/csv`（每种标注条件50对）、`annotation_pairs.json/csv`（150个状态的标注条件对比）、`REPORT.md` 和 `integrity.json`。评测前后核验整个v2数据目录SHA-256；不修改数据集、不训练。恢复时核对配置和已保存回复的重评分结果。

## v2 Qwen4-Max 非思考评测与完整模型对比

```bash
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_v2_remote --smoke-only
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.action_reasoning_v2_remote
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.compare_action_reasoning_v2
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_action_reasoning_v2_comparison
```

沿用已有 Token Plan Qwen4-Max 端点、`enable_thinking=false`、temperature=0、64输出token、非JSON模式和并发4。密钥从 `DASHSCOPE_API_KEY` 或本地忽略文件 `configs/token_plan.local.json` 的同名字段读取，不记录或输出密钥。请求仅发送预处理后的历史图像与问题，不发送标准答案、掩码或评分；图像编码及预处理复用既有Qwen4-Max入口，预算与Base相同。

运行器先复核本轮Base的全部300条输入与评分、数据SHA-256以及此前Qwen4-Max非思考配置，使用Base的同8条烟测；全部有效后继续292条。恢复时复用已有原始回复，不重复请求已完成样本。评分、无效输出收益处理和成对指标直接复用Base函数，不修改数据或问题。Qwen4-Max回复与单模型评分保存到 `outputs/evaluation/action_reasoning_smoke_v2/qwen4-max/`。

对比器仅在两个模型均完成300条且输入/评分一致时生成 `outputs/evaluation/action_reasoning_smoke_v2/base4b_vs_qwen4_max/`：`REPORT.md`、`comparison.json`、`metrics.csv`、`sample_comparison.csv`、`history_pair_comparison.csv`、`prediction_distribution.csv`。报告包含四个条件及整体的准确率、有效输出率、探索收益、最优收益差距、模型间差值、逐样本胜负、历史成对正确/决策改变/正确改变率，以及选项1–4和无效项的预测数量、比例及标准答案分布。

远端内部模型修订、精度和图像处理并非完全可控；报告记录端点与请求配置，结果是同一小型诊断集上的描述性比较。原始回复留在两模型源目录；对比CSV也保留双方回复原文。原Base产物不覆盖，数据与逐条结果仅保存在本地。

## 基础空间诊断：APRS Spatial Foundations Smoke v1

```bash
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.spatial_foundations
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_spatial_foundations
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_spatial_foundations
~/miniconda3/envs/qwen_vl/bin/python -m tools.action_reasoning_smoke_viewer \
  --dataset datasets/APRS_Spatial_Foundations_Smoke_v1 --port 8770
```

输出到独立的 `datasets/APRS_Spatial_Foundations_Smoke_v1/`，共100条，均只有一张带区域标记的模型输入图，不含有/无标注双版本：

- `region_observation_status.jsonl`：50条，R区域是否已观测。答案1=已观测，2=未观测，各25条。
- `unobserved_region_comparison.jsonl`：50条，A/B谁包含更多未观测球面面积。答案1=A，2=B，各25条。

`all.jsonl` 合并100条，`dataset_info.json` 使用既有ShareGPT格式；`manifest.json` 将每条记录连接到metadata。复用v2全部50个历史对照中的100个原状态和50张原全景；其中25对用于单区域、25对用于双区域。每个匹配上下文的两个例子框位置/大小、字母、颜色及问题完全相同，历史不同、标准答案相反；因此只看文字或框几何，即使按真实标签作最有利的查表选择，上限也仅为50%。两条匹配样本不能拆到训练/评测两侧，同源全景也须分组。

单区域在480×240掩码上要求连同外扩2格（1.5°）边界缓冲均为纯已观测或纯未观测；在1920×960独立重算后仍要求纯度≥99%。双区域均为部分观测，低分辨率未观测比例分别在10%–30%和70%–90%，高分辨率比例差≥35个百分点。两区域球面面积相差≤3%，且面积和比例两种比较均须给出相同赢家；标签使用绝对未观测球面面积。所有标签来自观测掩码的球面面积积分，不用黑色像素代替掩码；观测部分额外筛掉过暗难辨的区域（已观测部分按球面面积加权，至少80%的低分辨率像素区域RGB最大通道>18）。

框高9°，宽随纬度调整以控制球面面积；使用统一细线及R/A/B字母，不填色、不标赢家。单区域的正负样本在相同位置一一匹配；区域覆盖图像中心划分的四象限，位置配额在 `validation.json` 中明确报告。原始1920×960历史PNG及掩码原样复制，只有实际模型输入图增加标记，保留灰网格。干净历史、源姿态、标签和掩码均为离线检查材料，不作为额外输入。

查看器 <http://127.0.0.1:8770/> 可切换任务，查看实际问题、标注图、同框不同历史的离线对照；展开检查区可看原历史、区域观测比例、区域掩码、历史掩码和高分辨率结果。继续兼容既有动作v1/v2数据集。构建器拒绝覆盖非空输出或把输出放入源v2目录；`manifest.json` 记录源v2全部文件SHA-256，构建及验证前后都检查保持不变。本轮不训练、不调用任何模型，数据仅保存在本地。

## 基础空间诊断的两模型评测

```bash
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.spatial_foundations --backend base4b --smoke-only
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.spatial_foundations --backend base4b
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.spatial_foundations --backend qwen4-max --smoke-only
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.spatial_foundations --backend qwen4-max
~/miniconda3/envs/qwen_vl/bin/python -m evaluation.spatial_foundations --compare
~/miniconda3/envs/qwen_vl/bin/python -m unittest tests.test_spatial_foundations_evaluation
```

两模型先跑相同8条（每任务两对完整历史），全部为有效二选一答案后继续92条；烟测计入100条，恢复时不重复请求已保存样本。也可省略 `--smoke-only` 命令，由正式入口自动按两阶段执行。程序核对 `outputs/evaluation/action_reasoning_smoke_v2/` 下对应模型的参考配置：Base权重SHA-256、BF16、贪心、batch=2、8线程及软件版本不变；Qwen4-Max继续使用同一Token Plan端点、`enable_thinking=false`、temperature=0、并发4。均为64输出token、65536–737280像素预算；复用同一模型加载、图像预处理和远端传输函数。凭据读取方式与此前相同。

问题和输入图原样使用基础集记录，唯一有效输出是去除首尾空白后的单个1或2（3/4及解释性文字均无效）。单区域1=已观测、2=未观测；双区域1=A、2=B。每任务准确率、有效输出率以50条为分母；答案分布同时保存1、2、无效的数量及占比。历史对照指标以该任务全部25对为分母：成对正确要求两端均正确；决策改变要求两端均为有效且不同答案。标准答案每对翻转，因此正确改变/全部对数与成对正确率相同；额外保存改变内正确率。

输出在 `outputs/evaluation/spatial_foundations_smoke_v1/{base4b,qwen4-max}/`：`run.json`、`smoke.json`、`samples/*.json`（原始回复、输入和逐样本评分）、`sample_scores.csv`、`summary.json`、`history_pairs.json/csv`、`REPORT.md`、`integrity.json`。对比入口要求两模型各100条全部完成并且数据指纹/解析口径一致，写入同根目录的 `base4b_vs_qwen4_max/`，保存 `comparison.json`、`REPORT.md`、`metrics.csv`、`sample_comparison.csv`、`history_pair_comparison.csv`。后两份CSV保留两模型原文。所有结果仅在本地，不修改数据集、不训练。

## 空间增强训练数据 APRS_Spatial_SFT_v1

只构建与验证，不调用教师或基座模型。使用现有实机 FOV、初始 pan 居中的 EgoSphere 和锁定的 `qwen_vl` 环境：

```bash
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.spatial_sft
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_spatial_sft
~/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_spatial_sft_format
~/miniconda3/envs/qwen_vl/bin/python -m tools.action_reasoning_smoke_viewer \
  --dataset datasets/APRS_Spatial_SFT_v1 --port 8771
```

默认输出 `datasets/APRS_Spatial_SFT_v1/`，构建要求空目录，不覆盖既有数据。完整构建会耗时数十分钟，结束前不应将中间输出用于训练。`--source` 可指定同结构的官方 APRS 数据根目录，其同级必须有既有搜索测试集和 RL 验证清单；HOS/DOG 原始全景采用保守全集排除。`--seed` 默认固定。全量几何验证由构建命令自动执行；SFT 格式验证单独执行，只读取本地 tokenizer/processor，不加载模型权重。

训练 1000 条，四类依次为：单区域观测判断 100、双区域未观测比例比较 200、单动作五级探索收益预测 300、四候选探索决策 400。独立验证 200 条，配比 20/40/60/80。100 张训练全景和 20 张验证全景按原始全景 ID、内容 SHA-256 和历史对照组隔离。验证额外排除可追溯的既有 APRS SFT/GRPO 训练池。

排除全部既有空间 Smoke/Bench 来源、官方 Test、SmallFOV Test/200/400、RL val；HOS/DOG 全部原始全景作为它们所有验证/测试来源的保守超集。范围、清单指纹与零重叠审计保存在 `exclusions.json`、`panorama_split.json`、`validation.json`。构建前后核对既有空间评测产物哈希。

收益使用精确球面面积加权，定义为 `新观测射线面积 / 下一视野总面积`。五档为 `[0,.2)`、`[.2,.4)`、`[.4,.6)`、`[.6,.8)`、`[.8,1]`；低分辨率与全分辨率必须同档，距内部边界分别至少 .035/.025。单区域须在两种分辨率下至少 99% 已观测或未观测；双区域未观测比例差至少 .35；四候选前两名收益差在全分辨率至少 .13。

每个对照组具有相同全景、初始坐标、当前姿态、问题和区域框/动作，仅改变历史。单/双区域两种答案、单动作五档、决策四个赢家在组内各出现一次。单动作每档具有相同的左右 50°、上下 30° 分布；决策候选为四向等幅 25°/30°，有无候选轮廓各一半。因此问题全文查表的标签知情上限分别为 50%、50%、20%、25%；这个审计不证明真实泛化，当前数据也未覆盖斜向动作和多步规划。

查看器支持按划分和任务筛选、沿历史组跳转。主图及文字就是该条实际 SFT 输入；未来视野、真实收益、标签和观测掩码在折叠的离线检查区中。数据采用单图 ShareGPT，`dataset_info.json` 注册 train/validation；`sft_data_overrides.yaml` 仅提供现有流程的数据覆盖参数，保持 `aprs_qwen3_vl` 模板及 65536–737280 像素预算。不要将离线元数据加入模型输入。

本地正式产物包括 `train.jsonl`、`validation.jsonl`、图像/掩码/元数据、`DATASET_REPORT.md`、`validation.json` 和 `sft_format_validation.json`。这些数据及清单均不进入 Git。

收益任务额外要求未来视野中已观测内容至少80%可见（480×240检查图、精确球面权重、最大RGB通道值大于18）。过暗组整体调整pan后重绘，保持五个状态的当前姿态/初始坐标一致，并保持相对几何、动作和五档标签不变，详见 `visibility_audit.json`。旧HOS导出中缺原图的50个场景只能按场景ID排除（其中6个属于旧验证/测试），PanoWorld_sample的688个源场景按ID及可用的20张图像哈希排除；缺失原图无法核对内容哈希，这些附加来源的覆盖局限在报告中明确列出。APRS空间/搜索评测来源的原图清单完整。
