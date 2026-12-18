# PanoWorld 标注复核

## Outdoor 发布分片抽样

在 APRS_Lab 根目录用已有的 `qwen_vl` 环境运行。

```bash
python -m tools.panoworld_viewer --outdoor-sample --port 8780
```

访问 [http://127.0.0.1:8780](http://127.0.0.1:8780)。若服务运行在远程 Ubuntu，将远端的 8780 端口转发到本机的同一端口。

默认从 `~/datasets/PanoWorld` 只读打开两个分片，网页顶部可切换。

- `000020` 使用 `images/outdoor-000020.tar` 和 `metadata/outdoor-000000.jsonl.gz`。匹配项的 `data source` 为 `results_outdoor`，源图路径记录了 `Sphere360` 和 `panowan`。
- `000250` 使用 `images/outdoor-000250.tar` 和 `metadata/outdoor-000005.jsonl.gz`。匹配项的 `data source` 为 `results_panox`，源图路径位于 `outdoor/panox/images`。

每个分片按 `released_image_path` 的文件名精确匹配，核对发布编号和原图路径后独立无放回抽取 100 张。默认种子为 42，可用 `--dataset` 改变数据根目录，`--seed` 改变抽样。网页显示当前图像的来源，并可打开完整原始标注 JSON。加 `--stats` 可查看分片配对、匹配数和来源计数。

全景图上的目标框和下方列表都可点击。点击后，右侧按目标 BFoV 中心渲染 52.76° × 31.18° 透视图。滑块和数值框均可调整 Pan、Tilt，网页同时更新所选目标在视锥中的掩码可见比例。比例在原标注网格上检查掩码像素中心，再按纬度余弦加权。

`bbox_erp` 的像素边界使用 `mask_rle.size` 中的高、宽归一化，再映射到图像。右边界小于左边界表示跨接缝，网页分别显示两侧。原图分辨率从 JPEG 读取，标注网格单独显示。方向沿用 APRS 源 ERP 约定，中央为 Pan 0°、Tilt 0°，向右和向上分别为正。

## PanoSpace-Bench 测试标注

从 APRS_Lab 仓库根目录运行。使用已安装 NumPy 和 OpenCV 的 APRS Python 环境。

```bash
python -m tools.panoworld_viewer --dataset /home/xiaofeng/datasets/PanoWorld_sample
```

打开 [http://127.0.0.1:8776](http://127.0.0.1:8776)。服务只监听回环地址。如果服务运行在远程 Ubuntu，从本机浏览器访问时可将远端的 8776 端口转发到本机的同一端口。可用 `--port` 指定其他端口。

工具只显示 `test.jsonl` 中 `task_id == "referring_grounding_bfov"` 且 `image_path` 在数据根目录下有对应文件的条目。复核结论和备注按数据根目录及 `item_id` 保存到仓库的 `outputs/panoworld_viewer/reviews.sqlite3`。可用 `--review-db` 指定数据目录之外的文件。选择“待复核”并清空备注后保存，可以撤销该条复核。

## 坐标核对

PanoWorld 论文 §3.1 式 (1) 的 ERP 坐标约定与 APRS 的 `memory.projection.erp_to_perspective` 一致。全景中心为 yaw 0°、pitch 0°，yaw 向右为正，pitch 向上为正，±180° 位于左右接缝。对 20 个本地样本的目标中心透视渲染也验证了方向和原点，覆盖向下的垃圾箱、向上的红砖建筑和跨缝的金框镜。论文附录 B.1 式 (14) 定义了标注边界。左图按 yaw 和 pitch 的角度区间描边，在接缝两侧分别绘制。右图的目标 BFOV 模式将标注宽、高用作针孔相机的水平、垂直视场角，两侧画面采用各自的边界几何。[PanoWorld 论文](https://arxiv.org/html/2605.13169v1)

## 完整测试集统计

网页底部显示同一份统计，包括每个任务的计数、全景去重、尺寸分位数和直方图。也可以直接输出 JSON。

```bash
python -m tools.panoworld_viewer --dataset /home/xiaofeng/datasets/PanoWorld_sample --stats
```

全景数同时给出发布文件 `image_path`、场景 `scene_id` 和全景源文件 `original_image_path` 三种去重口径。全量统计含有派生视角。BFOV 尺寸与两种相机 FOV 的比较按标注宽、高分别做阈值判断。

## 训练数据整理与浏览

沿用已安装 NumPy、OpenCV 和 Pillow 的 `qwen_vl` 环境。在 APRS_Lab 根目录运行：

```bash
python -m tools.panoworld_viewer.prepare_train --dataset /home/xiaofeng/datasets/PanoWorld_train
python -m tools.panoworld_viewer --train --dataset /home/xiaofeng/datasets/PanoWorld_train --port 8777
```

打开 [http://127.0.0.1:8777](http://127.0.0.1:8777)。远端服务通过本机端口转发访问。浏览器可在全景上点击目标，或用下拉框切换。筛选选择至少有一个匹配目标的全景，同图完整目标列表仍可查看。小 FOV 用筛选时找到的取景方向，大 FOV 用原始 BFOV 中心。

脚本扫描本地的 `images/outdoor-*.tar` 和 `metadata/outdoor-*.jsonl.gz`。解包到 `images/outdoor/`，保留 TAR。匹配时验证发布名、原图文件名、`scene_id` 及可用的元数据编号。序列 ID 来自原文件名中的 UUID，`frame_number` 是采样帧的原编号。统计帧数为本地可用帧数。

### 输出

所有输出保存在数据根目录的 `aprs_train/`，路径字段相对于数据根目录。

- `panoramas.jsonl` 每图一条，保留全部已匹配的 `entities`，包括原始 Mask、标注和重定位信息。
- `tasks.jsonl` 每个入选目标一条，保留原始 BFOV、ERP BBox、Mask、描述和质量信息，并提供 APRS 使用的 `Description`、`Img_W/H`、`Box_X/Y/W/H` 和 `Box_Theta/Phi`。最后两项是实机参考视角。任务阶段无需初始 PT、轨迹或观测帧。
- `screening.jsonl` 每个已匹配目标一条，含可见率、筛选结论及全部未入选原因。原因可重叠。
- `stats.json` 完整统计，包括每序列的原始帧编号、全部类别、BFOV 直方图、质量分位和可见率。
- `images.json` 和 `browser.jsonl` 为浏览器的图像和目标索引。

### 筛选和坐标

入选要求 `local_reground.passed`、可用的指代表达和简述、经核对的 mask、实机可见率 ≥80%、重定位一致性 IoU ≥0.90 及语义置信度 ≥0.80。描述检查使用字段完整性和通用标签规则；重定位、语义置信度来自发布数据，后续人工复核可判断表达是否唯一。

`mask_rle` 按 COCO 非压缩 RLE 解码，列优先、首段是背景，`size` 为高、宽。用像素面积、半开 ERP BBox 与经纬方向交叉核对。发布 BBox 跨缝时右边界折回到图左；APRS 的 `bbox_xyxy` 以源图像素表示，跨缝右边界可超过图宽。yaw 从图心 0° 向右增加，pitch 向上增加，与 APRS 透视投影一致。

实机可见率用 52.76° × 31.18° 针孔视锥检查掩码像素中心，并按纬度余弦加权。先测 BFOV 中心，再对低于 80% 的目标搜索中心附近和掩码质心附近的无滚转视角。候选方向用掩码采样排序，最佳候选用全掩码重新计算。达到阈值的计数对应已找到的可行取景。阈值以下的结果取决于搜索覆盖。
