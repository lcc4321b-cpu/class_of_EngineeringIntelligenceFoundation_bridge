from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluator import displacement_metrics
from src.laser_sync import estimate_time_shift_seconds, load_two_column_csv


def main() -> int:
    args = parse_args()
    vision_time, vision_mm = _load_vision_csv(args.vision)
    laser_time, laser_mm = load_two_column_csv(args.laser)

    shift = estimate_time_shift_seconds(vision_time, vision_mm, laser_time, laser_mm)
    shifted_vision_time = vision_time - shift
    start = max(float(shifted_vision_time[0]), float(laser_time[0]))
    end = min(float(shifted_vision_time[-1]), float(laser_time[-1]))
    if end <= start:
        print("ERROR: aligned vision and laser time ranges do not overlap.")
        return 2

    dt = max(np.median(np.diff(shifted_vision_time)), np.median(np.diff(laser_time)))
    grid = np.arange(start, end, dt)
    vision_interp = np.interp(grid, shifted_vision_time, vision_mm)
    laser_interp = np.interp(grid, laser_time, laser_mm)
    metrics = displacement_metrics(vision_interp, laser_interp)
    metrics["estimated_time_shift_s"] = float(shift)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "laser_evaluation_summary.json"
    figure_path = output_dir / "laser_vs_vision.png"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    _plot(grid, vision_interp, laser_interp, figure_path)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"summary saved: {summary_path}")
    print(f"figure saved:  {figure_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare live optical-flow displacement with laser displacement.")
    parser.add_argument("--vision", default="outputs/live_displacement.csv", help="CSV from app_live_displacement.py")
    parser.add_argument("--laser", required=True, help="Two-column laser CSV: time_s, displacement_mm")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics and figure")
    return parser.parse_args()


def _load_vision_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    times: list[float] = []
    values: list[float] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                times.append(float(row["time_s"]))
                values.append(float(row["displacement_mm_filtered"]))
            except (KeyError, TypeError, ValueError):
                continue
    if not times:
        raise ValueError(f"No vision displacement data found in {path}")
    return np.array(times, dtype=float), np.array(values, dtype=float)


def _plot(time_s: np.ndarray, vision_mm: np.ndarray, laser_mm: np.ndarray, output_path: Path) -> None:
    error = vision_mm - laser_mm
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time_s, vision_mm, label="vision", linewidth=1.7)
    axes[0].plot(time_s, laser_mm, label="laser", linewidth=1.3)
    axes[0].set_ylabel("displacement (mm)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(time_s, error, color="tab:red", linewidth=1.3)
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[1].axhline(-0.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("vision - laser (mm)")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
