from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np


ARUCO_DICTIONARIES = {
    "DICT_4X4_50": cv.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv.aruco.DICT_5X5_100,
    "DICT_6X6_50": cv.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv.aruco.DICT_6X6_100,
}


@dataclass(frozen=True)
class ArucoMarker:
    marker_id: int
    corners: np.ndarray
    center: tuple[float, float]
    side_px: float


def get_aruco_dictionary(name: str) -> Any:
    if name not in ARUCO_DICTIONARIES:
        valid = ", ".join(sorted(ARUCO_DICTIONARIES))
        raise ValueError(f"Unsupported ArUco dictionary {name!r}. Valid: {valid}")
    return cv.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[name])


def detect_aruco_markers(frame: np.ndarray, dictionary_name: str) -> list[ArucoMarker]:
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    dictionary = get_aruco_dictionary(dictionary_name)
    parameters = cv.aruco.DetectorParameters()
    detector = cv.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []

    markers: list[ArucoMarker] = []
    for marker_corners, marker_id in zip(corners, ids.flatten()):
        pts = marker_corners.reshape(4, 2).astype(np.float32)
        side_lengths = [
            float(np.linalg.norm(pts[(idx + 1) % 4] - pts[idx]))
            for idx in range(4)
        ]
        center = tuple(np.mean(pts, axis=0).tolist())
        markers.append(
            ArucoMarker(
                marker_id=int(marker_id),
                corners=pts,
                center=(float(center[0]), float(center[1])),
                side_px=float(np.mean(side_lengths)),
            )
        )
    return markers


def estimate_mm_per_px_from_aruco(
    frame: np.ndarray,
    dictionary_name: str,
    marker_length_mm: float,
    marker_id: int | None = None,
) -> tuple[float | None, ArucoMarker | None]:
    markers = detect_aruco_markers(frame, dictionary_name)
    if marker_id is not None:
        markers = [marker for marker in markers if marker.marker_id == marker_id]
    if not markers:
        return None, None
    marker = max(markers, key=lambda item: item.side_px)
    if marker.side_px <= 0:
        return None, marker
    return float(marker_length_mm) / marker.side_px, marker


def roi_from_marker(marker: ArucoMarker, padding_px: int, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    min_xy = np.min(marker.corners, axis=0) - float(padding_px)
    max_xy = np.max(marker.corners, axis=0) + float(padding_px)
    x0 = max(0, int(np.floor(min_xy[0])))
    y0 = max(0, int(np.floor(min_xy[1])))
    x1 = min(width - 1, int(np.ceil(max_xy[0])))
    y1 = min(height - 1, int(np.ceil(max_xy[1])))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def aruco_rois_from_config(frame: np.ndarray, roi_config: dict[str, Any], dictionary_name: str) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    auto_config = roi_config.get("auto_aruco", {})
    if not auto_config.get("enabled", False):
        return None, None
    dynamic_id = auto_config.get("dynamic_marker_id")
    reference_ids = set(auto_config.get("reference_marker_ids") or [])
    padding = int(auto_config.get("roi_padding_px", 30))
    markers = detect_aruco_markers(frame, dictionary_name)

    dynamic_roi = None
    reference_roi = None
    for marker in markers:
        if dynamic_id is not None and marker.marker_id == int(dynamic_id):
            dynamic_roi = roi_from_marker(marker, padding, frame.shape)
        if reference_ids and marker.marker_id in {int(item) for item in reference_ids}:
            marker_roi = roi_from_marker(marker, padding, frame.shape)
            if reference_roi is None:
                reference_roi = marker_roi
            else:
                reference_roi = _union_roi(reference_roi, marker_roi, frame.shape)
    return dynamic_roi, reference_roi


def _union_roi(
    roi_a: tuple[int, int, int, int],
    roi_b: tuple[int, int, int, int],
    shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    ax, ay, aw, ah = roi_a
    bx, by, bw, bh = roi_b
    x0 = max(0, min(ax, bx))
    y0 = max(0, min(ay, by))
    x1 = min(width - 1, max(ax + aw, bx + bw))
    y1 = min(height - 1, max(ay + ah, by + bh))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)
