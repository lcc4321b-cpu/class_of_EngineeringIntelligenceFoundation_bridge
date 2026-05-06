from __future__ import annotations

from collections.abc import Sequence

import cv2 as cv
import numpy as np

from .roi import Roi, draw_roi


def draw_live_view(
    frame: np.ndarray,
    dynamic_roi: Roi,
    reference_roi: Roi | None,
    dynamic_points_drawer,
    reference_points_drawer,
    displacement_mm: float,
    raw_displacement_mm: float,
    confidence: float,
    mm_per_px: float,
    history: Sequence[float],
    reinitialized: bool,
    chart_points: int = 240,
    chart_height_px: int = 140,
) -> np.ndarray:
    view = frame.copy()
    draw_roi(view, dynamic_roi, (0, 220, 255), "dynamic")
    if reference_roi is not None:
        draw_roi(view, reference_roi, (90, 255, 90), "reference")
    dynamic_points_drawer(view, (0, 220, 255))
    if reference_points_drawer is not None:
        reference_points_drawer(view, (90, 255, 90))

    status_color = (0, 220, 0) if confidence >= 0.55 else (0, 180, 255)
    if confidence < 0.25:
        status_color = (0, 0, 255)
    lines = [
        f"disp filtered: {displacement_mm:+.3f} mm",
        f"disp raw:      {raw_displacement_mm:+.3f} mm",
        f"scale: {mm_per_px:.6f} mm/px",
        f"confidence: {confidence:.2f}",
        "keys: q quit | r reset | c reselect ROI | s screenshot",
    ]
    if reinitialized:
        lines.insert(4, "tracking: reinitialized")
    _draw_text_panel(view, lines, status_color)
    _draw_chart(view, list(history)[-chart_points:], chart_height_px)
    return view


def _draw_text_panel(frame: np.ndarray, lines: list[str], color: tuple[int, int, int]) -> None:
    x0, y0 = 16, 24
    width, height = 440, 28 + 24 * len(lines)
    overlay = frame.copy()
    cv.rectangle(overlay, (8, 8), (8 + width, 8 + height), (20, 20, 20), -1)
    cv.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for idx, line in enumerate(lines):
        cv.putText(
            frame,
            line,
            (x0, y0 + idx * 24),
            cv.FONT_HERSHEY_SIMPLEX,
            0.58,
            color if idx == 0 else (245, 245, 245),
            2 if idx == 0 else 1,
            cv.LINE_AA,
        )


def _draw_chart(frame: np.ndarray, values: list[float], chart_height: int) -> None:
    if len(values) < 2:
        return
    margin = 16
    width = min(520, frame.shape[1] - 2 * margin)
    height = min(chart_height, frame.shape[0] // 3)
    x0 = margin
    y0 = frame.shape[0] - height - margin
    overlay = frame.copy()
    cv.rectangle(overlay, (x0, y0), (x0 + width, y0 + height), (20, 20, 20), -1)
    cv.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    arr = np.array(values, dtype=float)
    max_abs = max(0.2, float(np.max(np.abs(arr))))
    xs = np.linspace(x0 + 8, x0 + width - 8, len(arr))
    mid_y = y0 + height // 2
    ys = mid_y - (arr / max_abs) * (height * 0.42)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    cv.line(frame, (x0 + 8, mid_y), (x0 + width - 8, mid_y), (120, 120, 120), 1)
    cv.polylines(frame, [pts], False, (0, 220, 255), 2, cv.LINE_AA)
    cv.putText(
        frame,
        f"+/- {max_abs:.2f} mm",
        (x0 + 12, y0 + 22),
        cv.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv.LINE_AA,
    )
