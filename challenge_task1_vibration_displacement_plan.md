# 工程智能基础挑战任务一完成方案（自动化光流版，审核版）

## 1. 任务重新界定

依据 `工程智能基础-桥梁小项目2.0.pptx`，挑战任务一是：

- 任务名称：`振动位移`。
- 任务要求：`运用手机建立位移监测方法`。
- 精度要求：位移测量结果与激光测距结果偏差不超过 `0.5 mm`。

经过修正，本方案不再把任务理解为“先录视频、后离线处理”，而是按自动化系统来设计：

> 打开手机/电脑摄像头后，系统自动识别测点与参考点，实时计算桥梁测点位移，持续输出位移时程曲线、当前位移值、CSV 数据和与激光测距的对比结果。

## 2. 开源调研结论

本方案优先复用成熟开源组件，而不是从零实现光流算法。

| 类别 | 可复用项目/工具 | 与本任务的关系 | 采用建议 |
| --- | --- | --- | --- |
| 实时光流基线 | [OpenCV Optical Flow](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) | 官方提供 `calcOpticalFlowPyrLK()` 稀疏 Lucas-Kanade 光流，可直接跟踪视频中的角点；也提供 Farneback 稠密光流 | 作为主实现 |
| 结构位移识别库 | [pyIDI](https://github.com/ladisk/pyidi) / [pyIDI docs](https://pyidi.readthedocs.io/en/stable/code/modules.html) | 面向图像位移识别，包含 Lucas-Kanade 与 Directional Lucas-Kanade 方法 | 作为算法参考和离线验证工具 |
| 视觉振动工具箱 | [ViMag](https://github.com/RLado/ViMag) | 可选择多个区域监测位移时程、计算频响、导出 CSV | 参考 UI 和输出形式 |
| 相机振动测量框架 | [VibrationTracker](https://github.com/YunhyeokHan/VibrationTracker) | 包含相机标定、ROI 初始化、目标跟踪、2D/3D 位移计算和 DIC | 参考完整系统架构 |
| DIC 工具 | [pyDIC](https://github.com/AnthonyA28/pyDIC) | 可从图像序列计算区域位移和应变场 | 作为备用离线精细分析 |
| 深度光流模型 | [RAFT](https://github.com/princeton-vl/RAFT) / [torchvision RAFT](https://docs.pytorch.org/vision/stable/models/raft.html) | 有预训练权重，可估计稠密光流 | 作为备选增强，不作为首选实时方案 |

关键判断：

- 光流法可行，而且很适合“打开摄像头自动输出”的目标。
- 首选不是深度模型，而是 OpenCV 的稀疏 Lucas-Kanade 光流。它实时、稳定、易调参，对单点/少量测点位移监测足够直接。
- RAFT 这类深度光流模型能复用预训练权重，但对普通电脑实时性、部署复杂度和毫米级计量稳定性不一定更优，建议只作为离线对照或复杂纹理条件下的备用模块。
- 结构位移场景必须加入尺度标定、固定参考点补偿和异常重跟踪，否则光流输出只是像素运动，无法直接满足 `0.5 mm` 精度验收。

## 3. 可行性评估

结论：**可行，但必须把光流做成“测量系统”，不能只调用一个光流函数。**

光流法适合本任务的原因：

- 桥梁振动位移通常是连续小位移，符合 Lucas-Kanade 光流“小运动、局部相似”的基本适用条件。
- 手机摄像头帧率足够时，相邻帧位移很小，光流跟踪会比较稳定。
- 只需输出跨中或指定测点的竖向位移，不需要完整三维重建，计算量可控。
- 通过固定参考点扣除相机抖动，可以把“相机运动”和“桥梁运动”分离。

主要风险：

- 如果画面中没有高质量角点，光流会漂移。
- 如果手机轻微晃动且没有参考点补偿，误差很容易超过 `0.5 mm`。
- 如果视场太大，`mm/px` 太粗，亚像素跟踪也难以满足毫米级精度。
- 如果光照变化、反光或运动模糊明显，光流可靠性会下降。

验收可行条件：

- 手机固定，不手持。
- 画面中同时包含桥梁动态测点和不随桥梁运动的固定参考点。
- 测点附近有清晰纹理、角点或轻量标记。
- 标尺或 ArUco 标记用于自动尺度换算。
- 采集分辨率和视场能达到建议的 `0.05-0.2 mm/px`。

## 4. 推荐总体方案

方案名称：

**实时 Lucas-Kanade 光流桥梁振动位移监测系统**

一句话描述：

用手机/摄像头实时拍摄桥梁跨中测点，系统自动选取动态 ROI 和固定参考 ROI，使用 Lucas-Kanade 光流跟踪特征点，扣除相机抖动后换算为毫米位移，并实时输出位移曲线和误差评价。

系统目标：

- 打开摄像头即可进入监测界面。
- 自动识别或半自动确认测点区域。
- 实时显示当前竖向位移 `mm`。
- 实时绘制位移时程曲线。
- 自动保存 `timestamp, displacement_mm, confidence` 到 CSV。
- 可导入激光测距数据，自动完成时间对齐和误差统计。

## 5. 自动化工作流

### 5.1 第一次使用：一次性标定

只在实验前做一次：

1. 打印棋盘格或 ArUco 标定板。
2. 用当前手机/摄像头拍摄标定图像。
3. 计算相机内参和畸变参数。
4. 保存为 `config/camera_calibration.yaml`。

如果时间紧，也可以先不做完整相机标定，但必须做平面尺度标定。

### 5.2 每次实验：自动启动流程

启动命令建议：

```bash
python app_live_displacement.py --camera 0 --config config/bridge_task1.yaml
```

启动后系统自动执行：

1. 打开摄像头。
2. 读取标定参数。
3. 检测画面中的 ArUco/标尺，计算 `mm_per_px`。
4. 自动寻找桥梁测点 ROI 和固定参考 ROI。
5. 在 ROI 内用 `goodFeaturesToTrack()` 选取强角点。
6. 开始实时 Lucas-Kanade 光流跟踪。
7. 用固定参考点估计相机平移/旋转，扣除相机抖动。
8. 将像素位移转换为毫米位移。
9. 实时显示曲线并写入 CSV。
10. 跟踪质量下降时自动重选特征点。

### 5.3 自动化程度分级

为了保证比赛现场稳妥，建议做两种模式：

| 模式 | 自动化程度 | 用途 |
| --- | --- | --- |
| `auto` | 自动识别 ArUco、自动选点、自动输出 | 正式展示目标 |
| `assist` | 允许第一次用鼠标框选动态 ROI 和参考 ROI，之后全自动输出 | 比赛现场兜底 |

答辩时主打 `auto`，但保留 `assist` 能显著降低现场翻车概率。

## 6. 核心算法设计

### 6.1 测点与参考点

需要同时跟踪两类点：

- 动态点：桥梁主梁跨中或激光测距对应位置。
- 参考点：桥台、实验台、支架等固定区域。

最终位移不直接取动态点光流，而是：

```text
bridge_motion_px = median(dynamic_points_t - dynamic_points_0)
camera_motion_px = median(reference_points_t - reference_points_0)
relative_motion_px = bridge_motion_px - camera_motion_px
displacement_mm = relative_motion_px_y * mm_per_px
```

如果摄像头存在轻微转动，则把参考点从“平移补偿”升级为“仿射/单应补偿”：

```text
H_t = estimate_transform(reference_points_0, reference_points_t)
dynamic_points_t_corrected = inverse(H_t) * dynamic_points_t
```

### 6.2 光流主方法：Lucas-Kanade

主算法采用 OpenCV：

```python
p0 = cv.goodFeaturesToTrack(gray0, mask=roi_mask, maxCorners=80,
                            qualityLevel=0.01, minDistance=5)
p1, status, err = cv.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                          winSize=(21, 21),
                                          maxLevel=3,
                                          criteria=(cv.TERM_CRITERIA_EPS |
                                                    cv.TERM_CRITERIA_COUNT, 30, 0.01))
```

推荐策略：

- 对动态 ROI 和参考 ROI 分别选点、分别跟踪。
- 使用中位数或 RANSAC 聚合多个点位移，避免单点漂移。
- 仅保留 `status == 1` 且误差较小的点。
- 点数低于阈值时自动重新检测角点。
- 输出置信度：有效点比例、光流误差中位数、参考点稳定性。

### 6.3 精度增强：亚像素与方向约束

为了接近 `0.5 mm` 精度，需要加入：

- `cornerSubPix()` 对初始角点做亚像素优化。
- 只取竖向位移分量，减少横向噪声影响。
- 对同一 ROI 的多个点取鲁棒中位数。
- 用 Savitzky-Golay 或低通滤波平滑曲线，但保留原始数据。
- 引入 pyIDI 的 Directional Lucas-Kanade 思路作为离线验证：如果桥梁主要竖向振动，可把方向约束设为竖向。

### 6.4 备用模型：RAFT/稠密光流

RAFT 或 Farneback 稠密光流不作为第一版主线，但可以作为增强：

- 当测点没有足够角点时，用 Farneback 或 RAFT 估计 ROI 内稠密运动场。
- 对 ROI 内竖向 flow 取中位数，得到位移。
- RAFT 优先使用 `torchvision.models.optical_flow.raft_small` 或官方 RAFT 预训练权重。

不把 RAFT 作为首选的原因：

- 需要 PyTorch 和较强 GPU，部署复杂。
- 预训练光流模型通常面向通用场景，不一定天然满足毫米级计量。
- 对本任务的少量测点实时跟踪来说，LK 光流更轻、更可控、更容易解释。

## 7. 软件架构建议

建议项目结构：

```text
bridge-displacement/
  app_live_displacement.py       # 实时主程序：打开摄像头并输出位移
  requirements.txt
  config/
    bridge_task1.yaml            # 摄像头、ROI、标尺、滤波、输出配置
    camera_calibration.yaml      # 相机标定结果
  src/
    camera.py                    # 摄像头读取、时间戳、分辨率设置
    calibration.py               # ArUco/棋盘格/标尺尺度标定
    roi_detector.py              # 自动/辅助 ROI 初始化
    optical_flow_tracker.py      # LK 光流跟踪
    motion_compensation.py       # 参考点相机抖动补偿
    displacement.py              # px 到 mm、滤波、置信度
    laser_sync.py                # 激光数据导入与时间对齐
    evaluator.py                 # MAE/RMSE/峰值误差计算
    visualization.py             # 实时曲线、状态灯、截图
  data/
    raw/
    laser/
  outputs/
    live_displacement.csv
    run_summary.json
    figures/
```

最小可运行版本只需要：

- `app_live_displacement.py`
- `src/optical_flow_tracker.py`
- `src/displacement.py`
- `config/bridge_task1.yaml`

## 8. 现场实验布置

### 8.1 硬件

- 手机或 USB 摄像头。
- 三脚架/夹具。
- 电脑运行 Python 程序。
- ArUco 标记或已知长度标尺。
- 可选补光灯。

### 8.2 标记布置

推荐布置：

- 桥梁跨中贴一个轻量高对比小标记，作为动态 ROI。
- 固定背景贴 2-4 个参考标记，作为相机抖动补偿。
- 同一平面附近放置一个已知尺寸 ArUco 或标尺，作为自动尺度换算。

如果不允许贴标记：

- 使用桥梁已有螺丝、边缘、孔洞或纹理作为动态 ROI。
- 但必须在预实验中验证角点质量，否则光流漂移风险较高。

### 8.3 摄像头参数

- 优先 `1080p 60fps` 或 `4K 30/60fps`。
- 视场尽量小，只覆盖测点和参考点。
- 固定曝光、固定对焦、固定白平衡。
- 避免超广角镜头。
- 目标区域高度建议大于 `80 px`。

## 9. 与激光测距对齐

自动对齐流程：

1. 程序启动后写入本机时间戳。
2. 实验开始时做一次明显的同步动作，例如轻触桥梁或放置车辆产生清晰峰值。
3. 导入激光测距 CSV。
4. 对视觉曲线和激光曲线做互相关，自动估计时间偏移。
5. 输出对齐后的曲线和误差。

评价指标：

```text
max_abs_error = max(abs(vision_mm - laser_mm))
mae = mean(abs(vision_mm - laser_mm))
rmse = sqrt(mean((vision_mm - laser_mm)^2))
peak_error = abs(max_abs(vision_mm) - max_abs(laser_mm))
correlation = corr(vision_mm, laser_mm)
```

重点汇报：

- 三次重复试验的最大绝对误差。
- 峰值误差是否小于 `0.5 mm`。
- 实时输出截图或录屏。
- 与激光测距的曲线叠加图。

## 10. 迭代计划

### 阶段一：实时光流最小闭环

- 打开摄像头。
- 手动框选动态 ROI 和参考 ROI。
- LK 光流跟踪。
- 输出实时位移曲线和 CSV。

验收标准：

- 程序连续运行 2 分钟不崩溃。
- 静止状态位移漂移小于 `0.2 mm/min`。
- 人为轻微位移时曲线响应方向正确。

### 阶段二：自动初始化

- 加入 ArUco/标尺检测。
- 自动计算 `mm_per_px`。
- 自动识别动态标记和参考标记。
- 跟踪丢失后自动重选点。

验收标准：

- 打开摄像头后 5 秒内开始输出位移。
- 低质量跟踪能自动报警或重初始化。

### 阶段三：激光对比与精度优化

- 导入激光测距数据。
- 自动时间对齐。
- 输出误差指标和图表。
- 调参比较 ROI 大小、特征点数量、滤波窗口、帧率。

验收标准：

- 三次试验至少一次达到 `0.5 mm` 以内。
- 给出误差来源和改进证据。

### 阶段四：答辩封装

- 整理源码和运行说明。
- 生成实验结果图。
- 准备项目 PPT。
- 录制一段实时演示视频，展示“打开摄像头自动输出”。

## 11. 小组分工

按 5 人小组建议：

- A：系统负责人，整合实时程序、配置文件和现场流程。
- B：实验负责人，处理手机固定、标记布置、光照、激光数据。
- C：光流算法负责人，实现 LK 跟踪、重初始化、置信度评价。
- D：精度负责人，实现参考点补偿、尺度换算、滤波、激光对齐。
- E：展示负责人，整理图表、录屏、PPT 和答辩讲稿。

## 12. 风险与对策

| 风险 | 影响 | 对策 |
| --- | --- | --- |
| ROI 内角点不足 | 光流漂移或丢失 | 增加高对比标记；自动调用 `goodFeaturesToTrack()` 重选点 |
| 手机微抖 | 位移误差偏大 | 固定夹具 + 固定参考点补偿 |
| 光照变化 | 特征点不稳定 | 固定曝光白平衡；补光；选择高对比标记 |
| 视场太大 | `mm/px` 不足 | 缩小画面范围；提高分辨率；适度光学变焦 |
| 深度模型部署慢 | 现场延迟或失败 | 主线使用 OpenCV LK；RAFT 只做备用/离线对比 |
| 自动识别失败 | 比赛现场无法启动 | 保留 `assist` 模式，一次框选后自动输出 |

## 13. 需要向老师确认的问题

1. 是否允许在桥梁跨中贴轻量高对比标记或 ArUco。
2. 是否允许在固定背景/支架上贴参考标记。
3. `0.5 mm` 是要求峰值误差、最大绝对误差，还是三次试验统计误差。
4. 激光测距数据是否能导出完整时间序列 CSV。
5. 现场是否允许电脑连接手机摄像头或 USB 摄像头实时运行程序。
6. 是否必须体现 AI 模型；如果必须，可把 RAFT/轻量目标检测作为增强模块，但主测量链路仍建议用 LK 光流保证实时性。

## 14. 最终推荐

主线采用 **OpenCV Lucas-Kanade 稀疏光流 + 固定参考点补偿 + ArUco/标尺自动尺度标定**。

这条路线最贴合你的判断：它能做成自动化任务，打开摄像头即可实时输出；同时比深度光流模型更轻、更稳、更容易解释，也更容易在竞赛现场把误差控制到 `0.5 mm` 以内。RAFT、pyIDI、ViMag、VibrationTracker 和 pyDIC 不应替代主线，而应分别作为模型增强、算法参考、界面参考、系统架构参考和离线验证工具。
