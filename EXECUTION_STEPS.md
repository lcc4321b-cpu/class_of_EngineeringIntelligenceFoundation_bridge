# 工程智能基础挑战任务一：具体执行指令

## 1. 先跑软件自检

在当前目录执行：

```bash
python tests/test_synthetic_displacement.py
```

预期输出：

```text
synthetic LK test: MAE=...px max_abs=...px
PASSED
```

这一步不需要摄像头，用合成视频验证 LK 光流、参考点补偿和位移输出链路是否正常。

## 2. 安装或确认依赖

如果本机缺包，执行：

```bash
python -m pip install -r requirements.txt
```

当前开发环境已确认存在 `OpenCV 4.10`、`numpy`、`PyYAML` 和 `matplotlib`。

## 3. 现场布置

1. 手机或 USB 摄像头固定在三脚架/夹具上，不能手持。
2. 画面中必须同时看到桥梁跨中测点和固定参考区域。
3. 跨中测点尽量贴轻量高对比标记；固定参考区域贴 2-4 个不随桥梁运动的参考标记。
4. 在同一平面附近放一个已知尺寸 ArUco 标记或标尺，用于 `mm_per_px` 标定。
5. 锁定曝光、对焦和白平衡，避免光照跳变。

## 4. 第一次实时运行

执行：

```bash
python app_live_displacement.py --config config/bridge_task1.yaml --camera 0
```

启动后会弹出 ROI 选择窗口：

1. 第一个窗口框选桥梁动态测点区域，按 Enter。
2. 第二个窗口框选固定参考区域，按 Enter。
3. 主监测窗口开始实时显示位移曲线。

快捷键：

- `q`：退出。
- `r`：重置跟踪零点。
- `c`：重新框选动态 ROI 和参考 ROI。
- `s`：保存当前监测截图。

输出文件：

```text
outputs/live_displacement.csv
outputs/live_view_*.png
```

## 5. 设置毫米尺度

如果程序启动时提示：

```text
WARNING: No scale found. Using 1.0 mm/px.
```

说明没有自动识别到 ArUco 标尺。此时需要手动测算 `mm_per_px` 并写入：

```yaml
scale:
  mm_per_px: 0.08
```

计算方式：

```text
mm_per_px = 标尺真实长度(mm) / 图像中标尺长度(px)
```

正式比赛前必须确认这个值，不能用默认 `1.0 mm/px`。

## 6. 固定 ROI 后免框选运行

第一次框选成功后，可以把终端打印出的 ROI 写入 `config/bridge_task1.yaml`：

```yaml
roi:
  mode: assist
  dynamic: [x, y, w, h]
  reference: [x, y, w, h]
```

之后再次运行会直接进入实时输出，不再弹窗框选。

## 7. 与激光测距对比

现场采集时保存：

```text
outputs/live_displacement.csv
data/laser/laser_run_01.csv
```

激光 CSV 建议两列：

```text
time_s, displacement_mm
```

执行：

```bash
python scripts/evaluate_with_laser.py --vision outputs/live_displacement.csv --laser data/laser/laser_run_01.csv
```

输出：

```text
outputs/laser_evaluation_summary.json
outputs/laser_vs_vision.png
```

其中 `laser_vs_vision.png` 会画出视觉位移、激光位移和误差曲线，并用 `±0.5 mm` 虚线标出验收阈值。

## 8. 当前第一版完成范围

已完成：

- 实时摄像头打开。
- LK 光流动态 ROI 跟踪。
- 固定参考 ROI 抖动补偿。
- 像素位移到毫米位移换算。
- 实时曲线显示。
- CSV 输出。
- 低质量跟踪自动重初始化。
- 合成位移测试。
- 激光测距 CSV 对比脚本。

下一步建议：

- 在真实桥梁模型上跑一次预实验。
- 固定 ROI 和 `mm_per_px`。
- 采集激光测距 CSV。
- 根据预实验误差调节 ROI、标尺尺度、滤波窗口和帧率。
