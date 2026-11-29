# APRS 人工主动视觉搜索标注

使用 APRS 的训练集和原始全景图模拟 1× PTZ 视角。相机视场角为 52.76° × 31.18°，RGB 为 1920×1080，EgoSphere 为 1920×960。

## 启动

在 APRS_Lab 根目录运行：

```bash
conda activate qwen_vl
python -m tools.aprs_annotator
```

在 Ubuntu 浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。工具使用环境中已有的 NumPy、OpenCV、Pillow、PyArrow 和 Python 标准库。默认读取 `/home/xiaofeng/datasets/APRS_dataset/data/train.parquet`，根据 `image_path` 读取全景图。可用 `--dataset`、`--output`、`--port` 调整数据集根目录、标注目录和本地端口。同一个输出目录同时只允许一个服务写入。

## 标注流程

1. 读目标描述，在全景图点击下一个视角中心。默认只有已观测像素显示原图。青色准星和轮廓表示当前相机中心和视野，黑色区域也可点选。
2. 两轴按最接近的 1° 变化量移动。yaw 走最短弧，半圈统一为 +180°。pitch 取可到达且位于 ±90° 以内的最近整数变化量。初始朝向保留原始精度。两轴变化都为 0° 时保持当前观测。
3. 可按需显示完整全景、目标框和中心、经纬网格和轨迹、目标框可见比例。可见比例用原始 ERP 框像素面积估算。累计覆盖率是 EgoSphere 有效像素占整个画布的比例。
4. **撤销上一步**恢复上一个观测和累计记忆，也可撤销 STOP。**重置当前任务**清空动作并回到初始观测。重置和撤销均保留辅助曝光记录。
5. 确认找到目标后点 **确认找到（STOP）**，再点 **保存并进入下一条**。仅有 MOVE 的片段也可保存，最后的观测保留供回放。**跳过当前任务**会标记该行已跳过并保留已有草稿。缺少有效朝向等必填字段的行会提示原因，可手动跳过。
6. 每次动作和首次开启辅助后自动保存。同一输出目录再次启动时会回到第一条未完成的任务及其最后观测，显示开关恢复默认关闭。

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

- `trajectory.json` 包含原始 Parquet 行、指令、初始及目标朝向、相机参数、标注状态和辅助曝光记录。`draft` 是待继续的草稿，`saved` 是已保存轨迹，`skipped` 是已跳过的行。辅助记录中的数字是首次开启时的零基观测序号，`null` 表示从未开启。
- `observations` 为每次取景保存朝向、图像相对路径、累计覆盖率和目标框可见比例。第一帧是初始观测，其后的帧是每次 MOVE 后的观测。PNG 为干净图像，训练 EgoSphere 以初始 yaw 为中心。
- `steps` 记录每条动作的 `before`、`after`、`observation_index` 和 `result_observation_index`，MOVE 另有 `requested_center`。动作格式是 `{"action":"move","delta_theta":17,"delta_phi":-8}` 或 `{"action":"stop"}`。
- 转换为 SFT 样本时，每个 step 用 `observation_index` 取移动前或确认时的 RGB 和 EgoSphere，加上轨迹的 `instruction` 作为输入，以 `action` 作为标签。STOP 的输入和结果观测相同。末尾只有 MOVE 的轨迹不会产生 STOP 标签。
