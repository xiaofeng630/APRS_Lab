# APRS 人工主动视觉搜索标注

使用 APRS 的训练集和原始全景图模拟 1× PTZ 视角。相机视场角为 52.76° × 31.18°，RGB 为 1920×1080，EgoSphere 为 1920×960。

## 启动

在 APRS_Lab 根目录运行：

```bash
conda activate qwen_vl
python -m tools.aprs_annotator
```

在 Ubuntu 浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。工具使用环境中已有的 NumPy、OpenCV、Pillow、PyArrow 和 Python 标准库。默认读取 `/home/xiaofeng/datasets/APRS_dataset/data/train.parquet`，根据 `image_path` 读取全景图。可用 `--dataset`、`--output`、`--port` 调整数据集根目录、标注目录和本地端口。同一个输出目录同时只允许一个服务写入。

## 人工标注全景图目标

从仓库根目录启动，在浏览器打开 [http://127.0.0.1:8766](http://127.0.0.1:8766)。

```bash
cd /home/xiaofeng/workspace/APRS_Lab
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.targets annotate
```

默认读取 `/home/xiaofeng/datasets/dog_dataset/panoramas_new` 的 6080×3040 PNG，
原始人工标注保存在同级的 `human_annotations/<全景图文件名>.json`。每次保存实时写盘，
重新打开会恢复上次选择的图片及已保存目标。可用 `--dataset`、`--annotations`、
`--image <文件名>` 和 `--port` 选择其他输入、标注目录或端口。

1. 左键拖出目标紧贴可见边缘的 BBox。滚轮围绕指针缩放，按住空格拖动、右键拖动或切换到 **拖动** 模式平移。跨缝目标先点 **居中接缝**，然后跨过虚线连续拖一个框。存档使用原图像素，跨缝框的右边界可超过 6080。
2. 画好 BBox 就能保存，类别和描述可稍后补充。空类别记录为 `未分类`，类别输入框支持历史补全。右侧显示最终 PT、1920×1080 透视图和可见率。低于 80% 的目标仍可标注，导出时跳过。小目标使用同样的条件。
3. 点 **保存目标** 持久化。可以点击现有框或目标列表修改类别、描述，或重画它的框。删除及撤销作用于当前图片。可在 **场景信息** 填写楼层、房间和场景 ID。同一场景 ID 会随样本进入后续搜索轨迹，留空时使用该图 SHA-256。
4. 点 **完成此图** 将图片纳入正式导出候选，**跳过此图** 会保留已存目标。新增、删除或重画目标框后重新标记完成。工具提醒先保存未提交的修改，或按 Esc 放弃后切换图片。

- `F` 适应画布，`M` 居中接缝，`[` 和 `]` 切换图片。
- `N` 新建，`Ctrl+S` 保存，`Delete` 删除当前目标，`Ctrl+Z` 撤销一次已保存的操作，`Esc` 放弃当前未提交修改。Mac 可用 Command 代替 Ctrl。编辑文字时 `Ctrl+Z` 沿用文本撤销。

### 批量补充和审核描述

画框后先退出标注服务，使用项目现有的 Qwen4-Max Token Plan 配置执行：

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.describe_targets
```

命令只选择未跳过图片中已有 BBox 且描述为空的目标。每张图本次最多请求一次，将完整 ERP、编号框图和原图坐标一起发送，默认给最小的目标附加最多 8 张高清原图局部。`--image <文件名>` 限制为单张，`--crops all` 允许为较大但难辨认的目标附加局部，`--crops none` 关闭局部图。

结果写回 `human_annotations`，保留已有描述、人工类别和 BBox。已校验的模型结果可供断点续跑，汇总写入 `description_summary.json`。无法可靠生成描述的目标留给人工补充。如需再次请求这类目标，传入 `--retry-unresolved`。

重新启动标注工具，按目标编号检查 **待审核** 的描述。可直接点 **审核通过**，也可修改后保存为人工描述。重新画框时会清除对应的旧模型描述。正式导出要求有效 BBox、完整描述和至少 80% 的最终可见率。无描述的目标会列入导出报告。

### 正式导出样本

审核后退出目标标注服务，再在同一环境追加正式样本。

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.targets export
```

默认追加到 `/home/xiaofeng/datasets/dog_dataset/samples`。导出复用 HFOV 52.76°、
VFOV 31.18° 和现有受约束随机初始视角分配器，默认种子 42，通过 `--seed` 调整。
新样本按现有最大编号继续递增，样本内的 `panorama.png` 与来源 PNG 使用硬链接，
因此 `--samples` 目录需与来源全景图位于同一文件系统。对应目标及场景信息保存在 `meta.json`，
标注来源为 `human`。结果写入标注目录的 `export_summary.json`。

同一批重跑可安全续接。已经导出的目标如有修改，报告会记录对应旧样本和变更状态。
如需用更新后的原始标注重新构建，传入独立的 `--samples <新目录>`。正式样本可直接交给下节的搜索轨迹标注器。

### 以人工框为参考复核整张全景

人工框只作为参考时，退出标注服务，运行 `refine_targets`。Qwen4-Max 先看完整 ERP，
再决定保留、调整、删除或新增目标。提示词使用随机初始方向和 52.76° × 31.18° 小视场下的主动搜索设定，
要求目标易于区分、描述能脱离全景朝向使用，并允许细致的小目标。候选会用同一套投影检查最终可见率。

```bash
python -m tools.aprs_annotator.refine_targets
```

默认读取 `human_annotations`，将候选写入同级的 `human_annotations_refined`。
每张图最多请求一次，已保存的候选可继续审核，重跑会跳过这些图片。
`refinement_summary.json` 逐项列出参考编号、保留、调框、删除、新增和筛选原因。
可用 `--image <文件名>` 只处理一张，也可用 `--output <目录>` 单独试跑。

审核时把候选目录传给现有标注器。候选图片初始为待完成，逐图审核后点 **完成此图**。
退出服务后将同一候选目录传给样本导出。

```bash
refined=/home/xiaofeng/datasets/dog_dataset/human_annotations_refined
python -m tools.aprs_annotator.targets annotate --annotations "$refined"
python -m tools.aprs_annotator.targets export --annotations "$refined"
```

## 为自采样本标注搜索轨迹

在项目根目录启动，浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。

```bash
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator --samples \
  --dataset /home/xiaofeng/datasets/dog_dataset/samples
```

`--samples` 默认读取上面的目录。打开工具会跳过已完成和待迁移的样本，优先恢复未完成样本的最新草稿。
顶部显示已完成数、总数和待迁移数。可随时用下拉列表切换样本，回来继续草稿。
起点直接读取样本 `meta.json` 中的初始 PT 和 `initial_rgb.jpg`，首帧 RGB 与 EgoSphere 采用同一张初始图。

可点击交互全景按 1° 步进移动，也可输入 yaw、pitch 按 0.1° 步进微调。每步更新当前 RGB 和历史 EgoSphere，
并自动保存草稿。**专家引导** 打开完整全景、目标框和最终参考图，**盲搜索** 关闭这些辅助。
目标框可见比例达到 80% 后可按 **确认找到（STOP）**，再按 **保存轨迹**，工具自动进入下一个待标样本。
也可保存至少一步 MOVE 的搜索片段。**撤销上一步** 撤销刚才的动作，**重置当前任务** 回到样本初始 PT。
投影为 1920×1080，HFOV 52.76°，VFOV 31.18°。

如需重标，从下拉列表选中已完成样本，点击 **重新标注** 并确认。
重标草稿单独暂存在隐藏的 `.trajectory-draft/`，保存成功后才原子替换正式轨迹。
重标过程中继续保留并导出原正式版本。

```text
sample_000001/
└── trajectory/
    ├── trajectory.json
    └── frames/
        ├── 000000_rgb.png
        ├── 000000_egosphere.png
        └── ...
```

`trajectory.json` 沿用人工标注 schema 1，记录样本、状态、目标描述和框、初始与参考 PT、
相机参数和显示辅助的启用步号。`observations` 记录 PT、RGB/EgoSphere 路径、覆盖率和目标可见率，
`steps` 记录动作、动作前后 PT 和对应观测索引。MOVE 增加观测，STOP 复用当前观测。

### 旧目录迁移

发现 `trajectories/trajectory_*/trajectory.json` 时，工具标记为旧格式待迁移并保留原件。
先停止标注器，核对旧记录的状态、步数、初始 PT 与逐帧图像。

- 只有零步草稿时，可将原 `trajectories/` 改名为 `.trajectories-legacy/`。再次启动后，
  工具会用样本的初始 JPEG 和 PT 开始标注。
- 有已保存记录时，人工选定一条正式轨迹并核对其帧文件，把该轨迹目录完整复制为样本的 `trajectory/`。
  原 `trajectories/` 保留。检查新版进度和 SFT 导出后再决定如何归档旧目录。
- 有已经记录 MOVE 的草稿时，先保留原件并核对初始图像和动作。含动作的旧草稿需要单独核验后再决定续标或重标，
  以避免将旧首帧与当前样本起点混用。

### 在标注前重新分配初始视角

在项目根目录运行。先规划，确认报告后用同一个 `--report-dir` 应用。

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.initial_views \
  --dataset /home/xiaofeng/datasets/dog_dataset/samples --seed 42 --dry-run

/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.initial_views \
  --dataset /home/xiaofeng/datasets/dog_dataset/samples --seed 42
```

`--dry-run` 只写计划和统计，`--sample sample_000001` 只应用这一条。规划始终以输入目录的全体样本为基准。
单样本写入测试可先把该样本复制到临时目录，再把临时样本目录传给 `--dataset`。
`--report-dir` 默认是样本目录同级的 `initial_views/`。重跑同一命令会读取原 `plan.json`，
续跑未完成样本并用 JPEG 指纹验证已完成的样本。改变随机种子、俯仰范围或 STOP 比例时使用新的报告目录。

- 默认随机种子为 42。按全景来源分组，对同源样本分散起始观察方向和目标相对方位。
- 以初始视线与目标中心方向的三维夹角规划四个区间，目标比例为 15%、25%、35%、25%。
  受限姿态或可见率约束可使实际分配偏离目标。
- `--pitch-min` 与 `--pitch-max` 默认为 −90° 和 +90°，可指定更窄的实际安装限位。
  yaw 连续 360°，规划和渲染均使用云台 0.1° PT 步进。 [海康规格书](https://assets.hikvision.com/prd/public/all/doc/m000065243/HM-TD5537T-7_W_Datasheet_en-US_20221026.pdf#page=2)
- `--stop-fraction` 默认为 0.05。用已有 BBox 与透视视锥相交的像素面积比例检查目标可见率，
  在 0°–30° 档保留少量初始可见率 ≥80% 的样本。带已有轨迹或草稿的样本会跳过。
- 只更新 `initial_rgb.jpg` 和 `meta.json` 中的初始 PT、可见率、球面角距、相对 PT 和方位角，
  并记录计划和 JPEG 指纹。正式更新与标注服务共用写锁，运行更新前先退出标注器。
  若中途退出，按原命令续跑后再开始相关样本的标注。
- `dry_run.json` 记录规划统计，`report.json` 另外记录实际完成和跳过结果。
  统计包括 yaw、pitch、角距档位、目标相对方向、初始可见率及同源起点间距。

### 导出动作 SFT

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m data_builder.prepare \
  --sample-trajectories /home/xiaofeng/datasets/dog_dataset/samples \
  --output /home/xiaofeng/datasets/dog_dataset/manual_sft
```

输出使用空目录，生成 `local_sft.jsonl` 和 LLaMA-Factory 的 `dataset_info.json`，注册名为 `local_sft`。
只导出各样本 `trajectory/` 中的正式轨迹，每步一条 ShareGPT 样本。模型输入为动作前的当前 RGB、该步 EgoSphere 和目标描述，
助手标签为相对 PT 的 MOVE JSON 或 STOP JSON，沿用 `datasets/action_sft/hos_train.jsonl` 的动作监督格式。
完整全景、目标框和最终参考 RGB 均留在标注端。不同目标若来自同一原始全景图，会共享 `scene_id`，
划分训练集和验证集时可按该字段分组。无人工推理文本时只导出动作标签。已有的空间推理配置需要独立提供推理标注。

## 自采 ERP 全景图

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
python -m tools.aprs_annotator --local --dataset /path/to/stitched-erp
```

在 Ubuntu 浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。

1. 选择目录中的全景 JPEG，在原图上拖出目标框并填写描述。框坐标按原图像素保存。若目标跨越全景左右接缝，勾选 **目标跨越左右接缝**，在两侧目标之间拖框，上下边缘对齐目标。粉色框会显示在图像两侧。
2. 点 **开始标注** 时默认随机生成一个球面方向。取消 **随机初始朝向** 后可输入 yaw（−180° 至 +180°）和 pitch（−90° 至 +90°）。全景左缘为 −180°，中心为 0°，向右增加 yaw，向上增加 pitch。
3. 点击交互式全景图移动视角，沿用两轴 1° 步进。当前 RGB、历史 EgoSphere 和目标可见比例始终显示，也可打开完整全景、目标框与中心、目标参考视角等辅助。当前视角覆盖目标框至少 80% 时可确认 STOP。也可保存仅含 MOVE 的搜索片段。
4. 点 **保存并新建任务** 后可继续选择同一张图片，重新画框并指定初始朝向。每条轨迹使用独立目录，服务重启时恢复未完成的草稿。

透视投影直接读取 6080×3040 原图，HFOV/VFOV 为 52.76°/31.18°，RGB 为 1920×1080，EgoSphere 为 1920×960。默认输出到所选 ERP 目录的 `annotations/`，沿用下文的 `trajectory.json` 和 `frames/` 结构。自采任务的 `parquet_row_index` 是本地任务编号。

标注完成后可按需导出 ShareGPT 清单。每条动作使用动作前的 RGB 和 EgoSphere，STOP 使用确认时的观测。同一张图片的不同任务共用场景 ID。导出目录必须为空。

```bash
python -m data_builder.prepare \
  --manual-annotations /path/to/stitched-erp/annotations \
  --output /path/to/stitched-erp/annotations/sft
```

## 云台视角对齐预览

```bash
conda activate qwen_vl
python -m tools.aprs_annotator --preview --panorama \
  /path/to/leveled/panorama.png
```

在浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，在右侧选择本机的真实云台 RGB。参考图保留长宽比。方向键调整 yaw 和 pitch，每次 1°，按住 Shift 为 0.1°。四个角度都可直接输入，按 Enter 应用，也可在数字框内按上下键以 0.1° 步进。HFOV/VFOV 默认为 52.76°/31.18°，启用 **16:9 联动** 后按 `tan(HFOV/2) / tan(VFOV/2) = 16/9` 同步另一轴。

点击 **下载 RGB 和参数** 或按 S，得到含 1920×1080 `rgb.png` 与 `parameters.json` 的 ZIP。仍可使用 `--preview --dataset <目录>` 预览目录中的最新 ERP。

## 自采 INSP 数据集自动构建

使用项目的 `qwen_vl` 环境，在仓库根目录运行。输入目录默认为
`/home/xiaofeng/datasets/dog_dataset/ori`，输出目录默认为
`/home/xiaofeng/datasets/dog_dataset`。只读取输入目录顶层的 `.insp` 文件。

```bash
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.batch \
  --input /home/xiaofeng/datasets/dog_dataset/ori \
  --output /home/xiaofeng/datasets/dog_dataset
```

在同一个输出目录重跑相同命令即可续跑。程序用原文件 SHA-256 识别内容相同的输入，
复用已校正 ERP、已保存的教师响应和标注，以及完整样本。已分配的编号在重启后保留。
`--limit 1` 只处理按文件名排序的第一张，省略该参数或传 `--limit 0` 即遍历全部。
`--timeout 180` 控制每次请求的超时秒数，`--retries 2` 设置限流、超时等可重试错误的额外尝试次数。
默认使用配置在 `configs/token_plan.local.json` 的百炼 Token Plan Qwen4-Max，也支持
`--api-config`、`--base-url`、`--model`。模型、地址或标定变化时使用另一个输出目录。

INSP 双鱼眼拼接和方案 B 校正由 `insp.py` 实现，复用 `leveling.py` 的三维球面重采样。
`--imu-config` 默认读取 `configs/insta360_one2_imu.json`，适用范围是实验使用的
Insta360 One2 机身、固件、镜头参数、IMU 偏置和已验证的拍摄姿态。
程序要求首帧位于可靠的静态 IMU 区间内，并检查加速度模长和方向范围。超出范围或数据缺失
在 `failed/` 记录，跳过该图的教师调用及样本生成。拼接采用固定镜头几何和重叠融合，
靠近相机的物体在接缝附近可能有视差。

`build_dataset.py` 提供教师标注、BBox 校验、可见率和 RGB 导出。全景图为 6080×3040。
初始视角为校正 ERP 中心，最终视角为目标框中心。两幅 RGB 均为 1920×1080，
HFOV 为 52.76°，VFOV 为 31.18°，最终视角中目标框的等面积球面可见比例最低为 80%。

- `samples/sample_000001/` 含 `panorama.png`、`initial_rgb.jpg`、`final_rgb.jpg`、`prompt.txt` 和 `meta.json`。所有目标使用全局编号，来自同一原图的样本通过硬链接共享 ERP。
- `panoramas/<SHA-256>/` 保存校正 ERP、IMU 校正报告与样本编号分配记录。
- `annotations/<SHA-256>/` 保存教师原始响应、请求记录和结构化标注。
- `failed/` 保存未完成的图及阶段错误，`summary.json` 保存累计统计及本次运行的 Token 消耗。

## 自采 ERP 数据集自动构建

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
python -m tools.aprs_annotator.build_dataset \
  --dataset /path/to/stitched-erp \
  --output /path/to/erp-export
```

输入目录顶层支持 JPG、JPEG 和 PNG，采用扩展名与文件格式一致、方向正常的 2:1 ERP 图片。默认教师为百炼 Token Plan 的 Qwen4-Max。`configs/token_plan.local.json` 的 `DASHSCOPE_API_KEY` 字段填写套餐专属密钥，该文件由 Git 忽略。可用 `--api-config` 和 `--base-url` 显式指定其他配套的凭据文件和 HTTPS 地址。教师每张图尝试提出 15～20 个目标。发送的 JPEG 去掉拍摄元数据并保留完整全景，宽度最高为 6080 像素。透视投影直接采样原图。 [Beyond Thinking 附录 A.1](https://arxiv.org/html/2605.09146v1#A1.SS1)

初始视角对准 ERP 中心，最终视角对准原图像素框中心。归一化框范围为 [0,1000]，原图像素框的右、下边界为开区间。跨接缝时 `bbox_xyxy` 展开为一个连续框，右边界和中心横坐标可超过原图宽度，同时保留拆分的像素框。以原图目标框内均匀采样估算可见比例，保留达到门槛的目标。

可用 `--hfov`、`--vfov`、`--rgb-width`、`--rgb-height`、`--zoom`、`--min-visible-ratio` 调整相机和过滤参数。默认值分别为 52.76°、31.18°、1920、1080、1.0 和 0.8。固定倍率按比例缩放针孔焦距，元数据同时记录基准 FOV 和实际有效 FOV。

```text
<output>/
├── source.json
├── summary.json
└── panoramas/
    └── <原图文件名>/
        ├── source.json                 # 原图 SHA-256
        ├── attempts/000001.json        # API 记录及原始响应
        ├── annotations.json            # 解析后的目标及无效候选
        └── samples/
            ├── export.json             # 导出参数、样例目录和可见比例过滤明细
            └── <编号>_<类别>/
                ├── initial_rgb.jpg
                ├── final_rgb.jpg
                ├── prompt.txt
                └── meta.json
```

使用同一输出目录重跑可续接。已经保存的教师标注直接复用；如果仅保存了有效原始响应，程序从响应恢复标注。修改相机参数或门槛会重新生成样本。想使用新教师模型或替换原图时，指定新的输出目录。单张失败会记录原因并继续处理；有失败时命令返回非零状态。`summary.json` 汇总每张图的候选、保留、过滤原因和 API 用量，`this_run` 单列本次新增 API 调用和 Token 消耗。

单图测试可用 `--image` 指定原图。再使用 `--leveling-report` 指向包含原图 SHA-256、拟合向上向量和三维旋转矩阵的测量 JSON，即可先校正球面。教师标注和 RGB 均使用原尺寸的 `leveled_erp.png`，样本元数据保留原图和校正图路径。校正版本使用独立输出目录。

## 英文原文与中文译文

任务区同时显示英文原文和简体中文译文。网页启动时读取 `.cache/aprs_annotator/descriptions.zh-CN.json`，可用 `--translations` 指定其他缓存。译文只用于界面，轨迹和 SFT 仍使用原始 `Description`。

首次准备缓存时，在已激活 `qwen_vl` 的项目根目录运行以下命令。安装和下载只写入项目的 Git 忽略目录。翻译在本机 CPU 批量生成，支持断点续跑，标注期间可以离线使用。 [Argos Translate](https://github.com/argosopentech/argos-translate) · [官方英中模型索引](https://github.com/argosopentech/argospm-index/blob/main/index.json)

```bash
mkdir -p .cache/aprs_annotator
curl -fL https://argos-net.com/v1/translate-en_zh-1_9.argosmodel \
  -o .cache/aprs_annotator/translate-en_zh-1_9.argosmodel
python -m pip install --target .deps/aprs-translate --no-deps ctranslate2==4.6.0
PYTHONPATH=.deps/aprs-translate python -m tools.aprs_annotator.translate_descriptions
```

缓存的键是完整英文原文，值是中文译文。遇到术语误译，可直接修正对应值后重启服务。再次生成时会保留现有非空译文。

## 标注流程

1. 读目标描述，在全景图点击下一个视角中心。默认只有已观测像素显示原图。青色准星和轮廓表示当前相机中心和视野，黑色区域也可点选。
2. 两轴按最接近的 1° 变化量移动。yaw 走最短弧，半圈统一为 +180°。pitch 取可到达且位于 ±90° 以内的最近整数变化量。初始朝向保留原始精度。两轴变化都为 0° 时保持当前观测。
3. 可按需显示完整全景、目标框和中心、经纬网格和轨迹、目标框可见比例。打开 **目标参考视角** 会用 `Box_Theta`、`Box_Phi` 渲染目标中心的 1920×1080 PTZ 图像。参考图只在界面显示，不计入实际取景、覆盖率或 SFT 图像。可见比例用原始 ERP 框像素面积估算。累计覆盖率是 EgoSphere 有效像素占整个画布的比例。
4. **撤销上一步**恢复上一个观测和累计记忆，也可撤销 STOP。**重置当前任务**清空动作并回到初始观测。重置和撤销均保留辅助曝光记录。
5. 确认找到目标后点 **确认找到（STOP）**，再点 **保存并进入下一条**。仅有 MOVE 的片段也可保存，最后的观测保留供回放。**跳过当前任务**会标记该行已跳过并保留已有草稿。缺少有效朝向等必填字段的行会提示原因，可手动跳过。
6. 每次动作和首次开启辅助后自动保存。同一输出目录再次启动时会回到第一条未完成的任务及其最后观测，显示开关恢复默认关闭。

## 失败与超时专项标注

使用准备好的 `APRS_Trajectories/manual-review-queue.json` 启动专项模式。

```bash
conda activate qwen_vl
python -m tools.aprs_annotator --retry
```

浏览器地址仍为 [http://127.0.0.1:8765](http://127.0.0.1:8765)。专项模式从 Parquet 原始朝向开始，HFOV/VFOV 为 120°/90°，RGB 为 1024×768，EgoSphere 为 1920×960。点击会选取最接近的合法离散动作。yaw 可选 −120、−60、−30、0、30、60、120、180°，pitch 可选 −90、−60、−30、0、30、60、90°，实际到达 pitch 必须在 ±90° 内。界面始终显示目标可见比例与 95% 参考值。由标注者确认 STOP 后保存，搜索步数不限。

轨迹按原始类别发布到 `APRS_Trajectories/<split>/failed/row-*/` 或 `APRS_Trajectories/<split>/timed_out/row-*/`，包含 `task.json`、`trajectory.json`、`metadata.json`、`panorama.jpg`、`configuration.json` 及 `step-*/` 下的 RGB、EgoSphere、状态和动作。发布状态为 `pending_review`，`action_source` 为 `human`。EgoSphere 使用正式教师输入的渲染样式。

草稿保存在 `.manual-review-drafts/`，独立进度为 `manual-review-progress.json`。正式教师构造程序会跳过清单中的保留任务。需要改用其他轨迹根目录时，传入 `--trajectories`。准备清单的入口是 `python -m tools.aprs_annotator.prepare_retry`，已存在清单时会拒绝再次归档。

## 输出结构

默认写入 `datasets/manual_annotations/aprs/`，每个子目录用从零开始的 Parquet 行号命名。整个输出目录由 Git 忽略。

```text
datasets/manual_annotations/aprs/
├── source.json                 # 原始数据集根目录、Parquet 相对路径和 SHA-256
└── train_000000/
    ├── trajectory.json
    └── frames/
        ├── 000000_rgb.png
        ├── 000000_egosphere.png
        ├── 000001_rgb.png
        └── 000001_egosphere.png
```

- `trajectory.json` 包含原始 Parquet 行、指令、初始及目标朝向、相机参数、标注状态和辅助曝光记录。`draft` 是待继续的草稿，`saved` 是已保存轨迹，`skipped` 是已跳过的行。辅助记录中的数字是首次开启时的零基观测序号，`null` 表示从未开启。目标参考视角对应 `target_view`。
- `observations` 为每次取景保存朝向、图像相对路径、累计覆盖率和目标框可见比例。第一帧是初始观测，其后的帧是每次 MOVE 后的观测。PNG 为干净图像，训练 EgoSphere 以初始 yaw 为中心。
- `steps` 记录每条动作的 `before`、`after`、`observation_index` 和 `result_observation_index`，MOVE 另有 `requested_center`。动作格式是 `{"action":"move","delta_theta":17,"delta_phi":-8}` 或 `{"action":"stop"}`。
- 转换为 SFT 样本时，每个 step 用 `observation_index` 取移动前或确认时的 RGB 和 EgoSphere，加上轨迹的 `instruction` 作为输入，以 `action` 作为标签。STOP 的输入和结果观测相同。末尾只有 MOVE 的轨迹不会产生 STOP 标签。
