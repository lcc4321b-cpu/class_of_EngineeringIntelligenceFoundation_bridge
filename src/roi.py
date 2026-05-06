from __future__ import annotations

import cv2 as cv
import numpy as np


Roi = tuple[int, int, int, int]


def clamp_roi(roi: Roi, shape: tuple[int, ...]) -> Roi:
    height, width = shape[:2]
    x, y, w, h = roi
    x = max(0, min(int(x), width - 1))
    y = max(0, min(int(y), height - 1))
    w = max(1, min(int(w), width - x))
    h = max(1, min(int(h), height - y))
    return x, y, w, h


def roi_mask(shape: tuple[int, int], roi: Roi) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    x, y, w, h = clamp_roi(roi, shape)
    mask[y : y + h, x : x + w] = 255
    return mask


def select_roi(frame: np.ndarray, title: str) -> Roi:
    selected = cv.selectROI(title, frame, fromCenter=False, showCrosshair=True)
    cv.destroyWindow(title)
    return clamp_roi(tuple(int(v) for v in selected), frame.shape)


def select_rois(frame: np.ndarray) -> tuple[Roi, Roi]:
    dynamic_roi = select_roi(frame, "Select DYNAMIC bridge ROI, press ENTER")
    reference_roi = select_roi(frame, "Select FIXED reference ROI, press ENTER")
    return dynamic_roi, reference_roi


def draw_roi(frame: np.ndarray, roi: Roi, color: tuple[int, int, int], label: str) -> None:
    x, y, w, h = clamp_roi(roi, frame.shape)
    cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv.putText(
        frame,
        label,
        (x, max(20, y - 8)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv.LINE_AA,
    )
