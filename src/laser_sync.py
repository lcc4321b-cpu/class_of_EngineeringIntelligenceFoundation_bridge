from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_two_column_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    times: list[float] = []
    values: list[float] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                times.append(float(row[0]))
                values.append(float(row[1]))
            except ValueError:
                continue
    if not times:
        raise ValueError(f"No numeric two-column data found in {path}")
    return np.array(times, dtype=float), np.array(values, dtype=float)


def estimate_time_shift_seconds(
    vision_time: np.ndarray,
    vision_mm: np.ndarray,
    laser_time: np.ndarray,
    laser_mm: np.ndarray,
) -> float:
    if len(vision_time) < 3 or len(laser_time) < 3:
        return 0.0
    start = max(float(vision_time[0]), float(laser_time[0]))
    end = min(float(vision_time[-1]), float(laser_time[-1]))
    if end <= start:
        return 0.0
    dt = max(np.median(np.diff(vision_time)), np.median(np.diff(laser_time)))
    grid = np.arange(start, end, dt)
    if len(grid) < 3:
        return 0.0
    vision_interp = np.interp(grid, vision_time, vision_mm)
    laser_interp = np.interp(grid, laser_time, laser_mm)
    vision_centered = vision_interp - np.mean(vision_interp)
    laser_centered = laser_interp - np.mean(laser_interp)
    corr = np.correlate(vision_centered, laser_centered, mode="full")
    lag_index = int(np.argmax(corr) - (len(grid) - 1))
    return float(lag_index * dt)
