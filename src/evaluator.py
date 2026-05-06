from __future__ import annotations

import numpy as np


def displacement_metrics(vision_mm: np.ndarray, laser_mm: np.ndarray) -> dict[str, float]:
    if len(vision_mm) != len(laser_mm):
        raise ValueError("vision_mm and laser_mm must have the same length")
    if len(vision_mm) == 0:
        raise ValueError("empty displacement arrays")
    error = vision_mm.astype(float) - laser_mm.astype(float)
    return {
        "max_abs_error_mm": float(np.max(np.abs(error))),
        "mae_mm": float(np.mean(np.abs(error))),
        "rmse_mm": float(np.sqrt(np.mean(error**2))),
        "peak_error_mm": float(abs(np.max(np.abs(vision_mm)) - np.max(np.abs(laser_mm)))),
        "correlation": float(np.corrcoef(vision_mm, laser_mm)[0, 1]) if len(vision_mm) > 1 else 0.0,
    }
