from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.displacement import DisplacementEstimator
from src.motion_compensation import subtract_reference_translation
from src.optical_flow_tracker import LKOpticalFlowTracker


TRACKING_CONFIG = {
    "max_corners": 80,
    "quality_level": 0.01,
    "min_distance": 5,
    "block_size": 7,
    "win_size": 21,
    "max_level": 3,
    "min_points": 8,
    "max_lk_error": 60.0,
    "reinit_on_low_points": True,
}


def main() -> int:
    frames, expected_y = _make_frames()
    dynamic_roi = (130, 55, 130, 130)
    reference_roi = (20, 55, 90, 130)
    first_gray = cv.cvtColor(frames[0], cv.COLOR_BGR2GRAY)
    dynamic_tracker = LKOpticalFlowTracker("dynamic", dynamic_roi, TRACKING_CONFIG)
    reference_tracker = LKOpticalFlowTracker("reference", reference_roi, TRACKING_CONFIG)
    dynamic_tracker.initialize(first_gray)
    reference_tracker.initialize(first_gray)
    estimator = DisplacementEstimator(mm_per_px=1.0, filter_enabled=False)

    measured: list[float] = [0.0]
    for frame in frames[1:]:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        dynamic = dynamic_tracker.update(gray)
        reference = reference_tracker.update(gray)
        relative = subtract_reference_translation(dynamic.offset_px, reference.offset_px)
        raw_mm, _ = estimator.update(relative)
        measured.append(raw_mm)

    expected = np.array(expected_y, dtype=float)
    actual = np.array(measured, dtype=float)
    error = actual - expected
    mae = float(np.mean(np.abs(error)))
    max_abs = float(np.max(np.abs(error)))
    print(f"synthetic LK test: MAE={mae:.3f}px max_abs={max_abs:.3f}px")
    if mae > 0.35 or max_abs > 1.0:
        print("FAILED: synthetic displacement error is too high.")
        return 1
    print("PASSED")
    return 0


def _make_frames() -> tuple[list[np.ndarray], list[float]]:
    rng = np.random.default_rng(42)
    height, width = 220, 300
    dynamic_base = np.array([160.0, 90.0])
    reference_base = np.array([45.0, 90.0])
    dynamic_points = rng.uniform([0, 0], [70, 70], size=(45, 2))
    reference_points = rng.uniform([0, 0], [50, 70], size=(35, 2))
    frames: list[np.ndarray] = []
    expected_y: list[float] = []

    for idx in range(90):
        displacement_y = 8.0 * math.sin(idx / 9.0)
        expected_y.append(displacement_y)
        frame = np.full((height, width, 3), 25, dtype=np.uint8)
        cv.rectangle(frame, (120, 45), (270, 185), (40, 40, 40), 1)
        cv.rectangle(frame, (15, 45), (115, 185), (40, 40, 40), 1)

        for point in dynamic_points:
            pos = dynamic_base + point + np.array([0.0, displacement_y])
            cv.circle(frame, tuple(np.round(pos).astype(int)), 2, (240, 240, 240), -1, cv.LINE_AA)
        for point in reference_points:
            pos = reference_base + point
            cv.circle(frame, tuple(np.round(pos).astype(int)), 2, (180, 255, 180), -1, cv.LINE_AA)
        frames.append(frame)
    return frames, expected_y


if __name__ == "__main__":
    raise SystemExit(main())
