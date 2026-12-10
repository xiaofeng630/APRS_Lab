# PanoWorld 标注复核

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
