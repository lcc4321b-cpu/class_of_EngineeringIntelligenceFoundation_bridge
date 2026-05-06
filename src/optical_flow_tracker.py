from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .roi import Roi, roi_mask


@dataclass
class TrackingResult:
    name: str
    offset_px: np.ndarray
    delta_px: np.ndarray
    confidence: float
    valid_points: int
    reinitialized: bool


class LKOpticalFlowTracker:
    def __init__(self, name: str, roi: Roi, config: dict) -> None:
        self.name = name
        self.roi = roi
        self.config = config
        self.prev_gray: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None
        self.offset_px = np.zeros(2, dtype=np.float64)
        self.last_delta_px = np.zeros(2, dtype=np.float64)
        self.last_confidence = 0.0
        self.last_reinitialized = False

    def initialize(self, gray: np.ndarray, reset_offset: bool = True) -> bool:
        points = self._detect_points(gray)
        self.prev_gray = gray.copy()
        self.prev_points = points
        self.last_reinitialized = True
        if reset_offset:
            self.offset_px = np.zeros(2, dtype=np.float64)
            self.last_delta_px = np.zeros(2, dtype=np.float64)
        self.last_confidence = 1.0 if points is not None and len(points) > 0 else 0.0
        return points is not None and len(points) > 0

    def reset(self, gray: np.ndarray) -> bool:
        return self.initialize(gray, reset_offset=True)

    def update(self, gray: np.ndarray) -> TrackingResult:
        if self.prev_gray is None or self.prev_points is None or len(self.prev_points) == 0:
            initialized = self.initialize(gray, reset_offset=False)
            return TrackingResult(
                self.name,
                self.offset_px.copy(),
                np.zeros(2, dtype=np.float64),
                1.0 if initialized else 0.0,
                0 if self.prev_points is None else int(len(self.prev_points)),
                True,
            )

        win_size = int(self.config.get("win_size", 21))
        max_level = int(self.config.get("max_level", 3))
        criteria = (
            cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT,
            30,
            0.01,
        )
        next_points, status, err = cv.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            winSize=(win_size, win_size),
            maxLevel=max_level,
            criteria=criteria,
        )

        if next_points is None or status is None:
            return self._handle_low_points(gray)

        status_mask = status.reshape(-1).astype(bool)
        err_values = err.reshape(-1) if err is not None else np.zeros(len(status_mask))
        max_error = float(self.config.get("max_lk_error", 45.0))
        quality_mask = status_mask & (err_values <= max_error)

        old_points = self.prev_points.reshape(-1, 2)[quality_mask]
        new_points = next_points.reshape(-1, 2)[quality_mask]
        valid_count = int(len(new_points))
        min_points = int(self.config.get("min_points", 12))

        if valid_count < min_points:
            if valid_count > 0:
                self._accumulate_delta(old_points, new_points)
            return self._handle_low_points(gray)

        delta = self._accumulate_delta(old_points, new_points)
        self.prev_gray = gray.copy()
        self.prev_points = new_points.reshape(-1, 1, 2).astype(np.float32)
        self.last_reinitialized = False
        self.last_confidence = self._confidence(valid_count, len(status_mask), err_values[quality_mask])
        return TrackingResult(
            self.name,
            self.offset_px.copy(),
            delta.copy(),
            self.last_confidence,
            valid_count,
            False,
        )

    def draw_points(self, frame: np.ndarray, color: tuple[int, int, int]) -> None:
        if self.prev_points is None:
            return
        for point in self.prev_points.reshape(-1, 2):
            cv.circle(frame, (int(point[0]), int(point[1])), 2, color, -1, cv.LINE_AA)

    def _detect_points(self, gray: np.ndarray) -> np.ndarray | None:
        mask = roi_mask(gray.shape, self.roi)
        points = cv.goodFeaturesToTrack(
            gray,
            mask=mask,
            maxCorners=int(self.config.get("max_corners", 90)),
            qualityLevel=float(self.config.get("quality_level", 0.01)),
            minDistance=float(self.config.get("min_distance", 6)),
            blockSize=int(self.config.get("block_size", 7)),
        )
        if points is None or len(points) == 0:
            return None
        criteria = (
            cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT,
            20,
            0.03,
        )
        cv.cornerSubPix(gray, points, (5, 5), (-1, -1), criteria)
        return points.astype(np.float32)

    def _accumulate_delta(self, old_points: np.ndarray, new_points: np.ndarray) -> np.ndarray:
        deltas = new_points.astype(np.float64) - old_points.astype(np.float64)
        delta = np.median(deltas, axis=0)
        self.offset_px += delta
        self.last_delta_px = delta
        return delta

    def _handle_low_points(self, gray: np.ndarray) -> TrackingResult:
        reinit = bool(self.config.get("reinit_on_low_points", True))
        valid_points = 0
        if reinit:
            self.initialize(gray, reset_offset=False)
            valid_points = 0 if self.prev_points is None else int(len(self.prev_points))
        self.last_confidence = 0.25 if valid_points > 0 else 0.0
        return TrackingResult(
            self.name,
            self.offset_px.copy(),
            self.last_delta_px.copy(),
            self.last_confidence,
            valid_points,
            True,
        )

    @staticmethod
    def _confidence(valid_count: int, total_count: int, errors: np.ndarray) -> float:
        if total_count <= 0 or valid_count <= 0:
            return 0.0
        ratio = min(1.0, valid_count / max(total_count, 1))
        if errors.size == 0:
            return float(ratio)
        median_error = float(np.median(errors))
        error_score = 1.0 / (1.0 + median_error / 15.0)
        return float(max(0.0, min(1.0, 0.65 * ratio + 0.35 * error_score)))
