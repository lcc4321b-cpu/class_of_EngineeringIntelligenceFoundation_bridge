from __future__ import annotations

import numpy as np


def subtract_reference_translation(
    dynamic_offset_px: np.ndarray,
    reference_offset_px: np.ndarray | None,
) -> np.ndarray:
    if reference_offset_px is None:
        return dynamic_offset_px.astype(float)
    return dynamic_offset_px.astype(float) - reference_offset_px.astype(float)
