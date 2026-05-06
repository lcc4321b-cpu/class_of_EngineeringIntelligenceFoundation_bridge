from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {
        "source": 0,
        "width": 1280,
        "height": 720,
        "fps": 60,
        "flip": False,
    },
    "scale": {
        "mm_per_px": None,
        "aruco": {
            "enabled": True,
            "dictionary": "DICT_4X4_50",
            "marker_length_mm": 20.0,
            "calibration_marker_id": None,
        },
    },
    "roi": {
        "mode": "assist",
        "dynamic": None,
        "reference": None,
        "auto_aruco": {
            "enabled": False,
            "dynamic_marker_id": None,
            "reference_marker_ids": [],
            "roi_padding_px": 30,
        },
    },
    "tracking": {
        "max_corners": 90,
        "quality_level": 0.01,
        "min_distance": 6,
        "block_size": 7,
        "win_size": 21,
        "max_level": 3,
        "min_points": 12,
        "max_lk_error": 45.0,
        "reinit_on_low_points": True,
    },
    "motion": {
        "component": "y",
        "invert_sign": False,
        "compensation": "translation",
    },
    "filter": {
        "enabled": True,
        "median_window": 5,
        "ema_alpha": 0.35,
    },
    "output": {
        "directory": "outputs",
        "csv_name": "live_displacement.csv",
        "screenshot_prefix": "live_view",
    },
    "display": {
        "enabled": True,
        "chart_points": 240,
        "chart_height_px": 140,
    },
}


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return _merge_dict(DEFAULT_CONFIG, loaded)


def parse_camera_source(source: Any) -> int | str:
    if isinstance(source, int):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return str(source)


def as_roi(value: Any) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"ROI must be [x, y, width, height], got: {value}")
    x, y, w, h = (int(round(float(v))) for v in value)
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h
