# APRS 人工主动视觉搜索标注

使用 APRS 的训练集和原始全景图模拟 1× PTZ 视角。相机视场角为 52.76° × 31.18°，RGB 为 1920×1080，EgoSphere 为 1920×960。

## 启动

在 APRS_Lab 根目录运行：

```bash
conda activate qwen_vl
python -m tools.aprs_annotator
```

在 Ubuntu 浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。工具使用环境中已有的 NumPy、OpenCV、Pillow、PyArrow 和 Python 标准库。默认读取 `/home/xiaofeng/datasets/APRS_dataset/data/train.parquet`，根据 `image_path` 读取全景图。可用 `--dataset`、`--output`、`--port` 调整数据集根目录、标注目录和本地端口。同一个输出目录同时只允许一个服务写入。

## 自采 ERP 全景图

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
python -m tools.aprs_annotator --local --dataset /home/xiaofeng/datasets/dog_dataset
```

在 Ubuntu 浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。

1. 选择目录中的全景 JPEG，在原图上拖出目标框并填写描述。框坐标按原图像素保存。若目标跨越全景左右接缝，勾选 **目标跨越左右接缝**，在两侧目标之间拖框，上下边缘对齐目标。粉色框会显示在图像两侧。
2. 点 **开始标注** 时默认随机生成一个球面方向。取消 **随机初始朝向** 后可输入 yaw（−180° 至 +180°）和 pitch（−90° 至 +90°）。全景左缘为 −180°，中心为 0°，向右增加 yaw，向上增加 pitch。
3. 点击交互式全景图移动视角，沿用两轴 1° 步进。当前 RGB、历史 EgoSphere 和目标可见比例始终显示，也可打开完整全景、目标框与中心、目标参考视角等辅助。当前视角覆盖目标框至少 80% 时可确认 STOP。也可保存仅含 MOVE 的搜索片段。
4. 点 **保存并新建任务** 后可继续选择同一张图片，重新画框并指定初始朝向。每条轨迹使用独立目录，服务重启时恢复未完成的草稿。

透视投影直接读取 6080×3040 原图，HFOV/VFOV 为 52.76°/31.18°，RGB 为 1920×1080，EgoSphere 为 1920×960。默认输出到 `/home/xiaofeng/datasets/dog_dataset/annotations`，沿用下文的 `trajectory.json` 和 `frames/` 结构。自采任务的 `parquet_row_index` 是本地任务编号。

标注完成后可按需导出 ShareGPT 清单。每条动作使用动作前的 RGB 和 EgoSphere，STOP 使用确认时的观测。同一张图片的不同任务共用场景 ID。导出目录必须为空。

```bash
python -m data_builder.prepare \
  --manual-annotations /home/xiaofeng/datasets/dog_dataset/annotations \
  --output /home/xiaofeng/datasets/dog_dataset/annotations/sft
```

## 云台视角对齐预览

```bash
conda activate qwen_vl
python -m tools.aprs_annotator --preview --panorama \
  /home/xiaofeng/datasets/dog_dataset_generated_leveled_test/panoramas/IMG_20261206_140140_318.JPG/leveled_erp.png
```

在浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，在右侧选择本机的真实云台 RGB。参考图保留长宽比。方向键调整 yaw 和 pitch，每次 1°，按住 Shift 为 0.1°。四个角度都可直接输入，按 Enter 应用，也可在数字框内按上下键以 0.1° 步进。HFOV/VFOV 默认为 52.76°/31.18°，启用 **16:9 联动** 后按 `tan(HFOV/2) / tan(VFOV/2) = 16/9` 同步另一轴。

点击 **下载 RGB 和参数** 或按 S，得到含 1920×1080 `rgb.png` 与 `parameters.json` 的 ZIP。仍可使用 `--preview --dataset <目录>` 预览目录中的最新 ERP。

## 自采 ERP 数据集自动构建

```bash
cd /home/xiaofeng/workspace/APRS_Lab
conda activate qwen_vl
python -m tools.aprs_annotator.build_dataset \
  --dataset /home/xiaofeng/datasets/dog_dataset \
  --output /home/xiaofeng/datasets/dog_dataset_generated_token_plan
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

批量自采数据正式入口（在项目根目录运行）：

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.batch \
  --dataset /home/xiaofeng/datasets/dog_dataset \
  --output /home/xiaofeng/datasets/dog_dataset_generated
```

`--limit 2` 用于小批验证；去掉后处理全部图片。同一输出目录重复运行恢复校正、教师响应和完整样本。
`--timeout 180` 为单次 API 超时秒数，`--retries 2` 为额外重试次数。
`--api-config`、`--base-url`、`--model` 沿用原教师配置，默认 qwen4-max。
`--hfov 52.76 --vfov 31.18 --rgb-width 1920 --rgb-height 1080 --min-visible-ratio 0.8`
控制固定 1× 相机和筛选阈值。改变相机、教师或提示词需使用新的输出目录。

水平估计使用 8 个 90° 透视方向的长线段球面反投影，RANSAC 及加权 SVD
拟合现场竖直方向。至少 12 条内点、3 个方向、35% 加权共识及小于 1° 中位残差
才自动接受；不足则写入 failed 并停止该图后续处理。0.25° 以内直接保存原像素。
这是结构线索估计，可信度是线段共识比例，并非统计概率；待审核图片需人工检查。

正式样本位于 `samples/sample_000001/`，每份包含完整 panorama.png（优先硬链接）、
两个干净 RGB、UTF-8 prompt.txt 和带校正报告的 meta.json。
`panoramas` 保留校正报告、完整 ERP 和可恢复的透视缓存；`annotations` 保留原始
教师请求日志及解析 JSON；`failed` 保留失败/待审核报告；summary.json 每张处理后更新。
输出目录写锁防止并发编号冲突，原图 SHA-256 隔离同名文件并共享完全相同的输入。

为待审核图片生成静态人工检查材料（不调用 API、不批准图片）：

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.aprs_annotator.review_materials \
  --output /home/xiaofeng/datasets/dog_dataset_generated
```

打开输出下的 `review/README.md`，或直接查看各目录的 `perspective_comparison.jpg`。
每行是一个方向，左列原图、右列候选校正，黄色线为固定水平/竖直参照；
检查多个方向的门框、立柱、墙角是否竖直。`panorama_before_after.jpg` 提供全景总览。
这些均为缩略检查图，不改变原图、校正缓存或训练样本；
`decision.json` 供记录结论，重跑保留已有记录，修改它不会自动放行样本。
