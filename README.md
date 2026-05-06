# 工程智能基础挑战任务一：实时光流位移监测

本项目实现“打开摄像头，自动/辅助选点，实时输出桥梁振动位移”的第一版系统。

核心方法：

- OpenCV Lucas-Kanade 稀疏光流跟踪动态测点。
- 固定参考 ROI 补偿摄像头轻微抖动。
- ArUco/手动标尺提供 `mm_per_px` 尺度。
- 实时显示位移曲线并保存 CSV。

快速开始：

```bash
python tests/test_synthetic_displacement.py
python app_live_displacement.py --config config/bridge_task1.yaml --camera 0
python scripts/evaluate_with_laser.py --vision outputs/live_displacement.csv --laser data/laser/laser_run_01.csv
```

详细现场步骤见 [EXECUTION_STEPS.md](EXECUTION_STEPS.md)。
