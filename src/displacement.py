from __future__ import annotations

from collections import deque

import numpy as np


class DisplacementEstimator:
    def __init__(
        self,
        mm_per_px: float,
        component: str = "y",
        invert_sign: bool = False,
        filter_enabled: bool = True,
        median_window: int = 5,
        ema_alpha: float = 0.35,
    ) -> None:
        if component not in {"x", "y"}:
            raise ValueError("component must be 'x' or 'y'")
        if mm_per_px <= 0:
            raise ValueError("mm_per_px must be positive")
        self.mm_per_px = float(mm_per_px)
        self.component_index = 0 if component == "x" else 1
        self.sign = -1.0 if invert_sign else 1.0
        self.filter_enabled = filter_enabled
        self.values: deque[float] = deque(maxlen=max(1, int(median_window)))
        self.ema_alpha = float(ema_alpha)
        self.filtered_value: float | None = None

    def reset(self) -> None:
        self.values.clear()
        self.filtered_value = None

    def update(self, relative_offset_px: np.ndarray) -> tuple[float, float]:
        raw_mm = (
            float(relative_offset_px[self.component_index])
            * self.mm_per_px
            * self.sign
        )
        if not self.filter_enabled:
            return raw_mm, raw_mm

        self.values.append(raw_mm)
        median_value = float(np.median(np.array(self.values, dtype=float)))
        if self.filtered_value is None:
            self.filtered_value = median_value
        else:
            alpha = max(0.0, min(1.0, self.ema_alpha))
            self.filtered_value = alpha * median_value + (1.0 - alpha) * self.filtered_value
        return raw_mm, float(self.filtered_value)
