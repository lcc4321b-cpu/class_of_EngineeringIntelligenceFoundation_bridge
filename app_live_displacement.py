from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2 as cv

from src.calibration import (
    aruco_rois_from_config,
    estimate_mm_per_px_from_aruco,
)
from src.config import as_roi, load_config, parse_camera_source
from src.displacement import DisplacementEstimator
from src.motion_compensation import subtract_reference_translation
from src.optical_flow_tracker import LKOpticalFlowTracker
from src.roi import select_rois
from src.visualization import draw_live_view


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    camera_config = config["camera"]
    camera_source = parse_camera_source(args.camera if args.camera is not None else camera_config["source"])
    cap = cv.VideoCapture(camera_source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera/video source: {camera_source}")
        return 2

    _configure_capture(cap, camera_config)
    ok, frame = cap.read()
    if not ok:
        print("ERROR: Camera opened but did not return a frame.")
        return 2
    if camera_config.get("flip", False):
        frame = cv.flip(frame, 1)

    mm_per_px = _resolve_scale(frame, config)
    dynamic_roi, reference_roi = _resolve_rois(frame, config)

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    dynamic_tracker = LKOpticalFlowTracker("dynamic", dynamic_roi, config["tracking"])
    reference_tracker = LKOpticalFlowTracker("reference", reference_roi, config["tracking"]) if reference_roi else None
    dynamic_tracker.initialize(gray)
    if reference_tracker is not None:
        reference_tracker.initialize(gray)

    estimator = DisplacementEstimator(
        mm_per_px=mm_per_px,
        component=config["motion"].get("component", "y"),
        invert_sign=bool(config["motion"].get("invert_sign", False)),
        filter_enabled=bool(config["filter"].get("enabled", True)),
        median_window=int(config["filter"].get("median_window", 5)),
        ema_alpha=float(config["filter"].get("ema_alpha", 0.35)),
    )

    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / config["output"]["csv_name"]
    history: deque[float] = deque(maxlen=int(config["display"].get("chart_points", 240)))

    print("Live displacement monitoring started.")
    print(f"  camera source: {camera_source}")
    print(f"  dynamic roi:   {dynamic_roi}")
    print(f"  reference roi: {reference_roi}")
    print(f"  scale:         {mm_per_px:.6f} mm/px")
    print(f"  output csv:    {csv_path}")
    print("Keys: q quit | r reset | c reselect ROI | s screenshot")

    start_time = time.perf_counter()
    frame_index = 0
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "time_s",
                "frame_index",
                "displacement_mm_raw",
                "displacement_mm_filtered",
                "dynamic_offset_px_x",
                "dynamic_offset_px_y",
                "reference_offset_px_x",
                "reference_offset_px_y",
                "relative_offset_px_x",
                "relative_offset_px_y",
                "mm_per_px",
                "confidence",
                "dynamic_points",
                "reference_points",
                "reinitialized",
            ]
        )

        while True:
            ok, frame = cap.read()
            if not ok:
                print("End of stream.")
                break
            if camera_config.get("flip", False):
                frame = cv.flip(frame, 1)
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            frame_index += 1

            dynamic_result = dynamic_tracker.update(gray)
            reference_result = reference_tracker.update(gray) if reference_tracker is not None else None
            reference_offset = reference_result.offset_px if reference_result is not None else None
            relative_offset = subtract_reference_translation(dynamic_result.offset_px, reference_offset)
            raw_mm, filtered_mm = estimator.update(relative_offset)
            history.append(filtered_mm)

            confidence = dynamic_result.confidence
            reference_points = 0
            reinitialized = dynamic_result.reinitialized
            if reference_result is not None:
                confidence = min(confidence, reference_result.confidence)
                reference_points = reference_result.valid_points
                reinitialized = reinitialized or reference_result.reinitialized

            elapsed = time.perf_counter() - start_time
            writer.writerow(
                [
                    f"{elapsed:.6f}",
                    frame_index,
                    f"{raw_mm:.6f}",
                    f"{filtered_mm:.6f}",
                    f"{dynamic_result.offset_px[0]:.6f}",
                    f"{dynamic_result.offset_px[1]:.6f}",
                    f"{0.0 if reference_offset is None else reference_offset[0]:.6f}",
                    f"{0.0 if reference_offset is None else reference_offset[1]:.6f}",
                    f"{relative_offset[0]:.6f}",
                    f"{relative_offset[1]:.6f}",
                    f"{mm_per_px:.9f}",
                    f"{confidence:.4f}",
                    dynamic_result.valid_points,
                    reference_points,
                    int(reinitialized),
                ]
            )

            if config["display"].get("enabled", True):
                view = draw_live_view(
                    frame=frame,
                    dynamic_roi=dynamic_roi,
                    reference_roi=reference_roi,
                    dynamic_points_drawer=dynamic_tracker.draw_points,
                    reference_points_drawer=reference_tracker.draw_points if reference_tracker is not None else None,
                    displacement_mm=filtered_mm,
                    raw_displacement_mm=raw_mm,
                    confidence=confidence,
                    mm_per_px=mm_per_px,
                    history=history,
                    reinitialized=reinitialized,
                    chart_points=int(config["display"].get("chart_points", 240)),
                    chart_height_px=int(config["display"].get("chart_height_px", 140)),
                )
                cv.imshow("Bridge displacement monitor", view)
                key = cv.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    dynamic_tracker.reset(gray)
                    if reference_tracker is not None:
                        reference_tracker.reset(gray)
                    estimator.reset()
                    history.clear()
                    start_time = time.perf_counter()
                    print("Tracking reset.")
                if key == ord("c"):
                    dynamic_roi, reference_roi = select_rois(frame)
                    dynamic_tracker = LKOpticalFlowTracker("dynamic", dynamic_roi, config["tracking"])
                    reference_tracker = LKOpticalFlowTracker("reference", reference_roi, config["tracking"])
                    dynamic_tracker.initialize(gray)
                    reference_tracker.initialize(gray)
                    estimator.reset()
                    history.clear()
                    print(f"ROIs updated: dynamic={dynamic_roi}, reference={reference_roi}")
                if key == ord("s"):
                    screenshot_path = output_dir / f"{config['output']['screenshot_prefix']}_{frame_index:06d}.png"
                    cv.imwrite(str(screenshot_path), view)
                    print(f"Screenshot saved: {screenshot_path}")

    cap.release()
    cv.destroyAllWindows()
    print(f"CSV saved: {csv_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time bridge displacement monitor using LK optical flow.")
    parser.add_argument("--config", default="config/bridge_task1.yaml", help="Path to YAML config.")
    parser.add_argument("--camera", default=None, help="Camera index or video file path. Overrides config.")
    return parser.parse_args()


def _configure_capture(cap: cv.VideoCapture, camera_config: dict) -> None:
    width = int(camera_config.get("width") or 0)
    height = int(camera_config.get("height") or 0)
    fps = int(camera_config.get("fps") or 0)
    if width > 0:
        cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    if fps > 0:
        cap.set(cv.CAP_PROP_FPS, fps)


def _resolve_scale(frame, config: dict) -> float:
    scale_config = config["scale"]
    configured_scale = scale_config.get("mm_per_px")
    if configured_scale is not None:
        return float(configured_scale)

    aruco_config = scale_config.get("aruco", {})
    if aruco_config.get("enabled", True):
        mm_per_px, marker = estimate_mm_per_px_from_aruco(
            frame,
            dictionary_name=aruco_config.get("dictionary", "DICT_4X4_50"),
            marker_length_mm=float(aruco_config.get("marker_length_mm", 20.0)),
            marker_id=aruco_config.get("calibration_marker_id"),
        )
        if mm_per_px is not None:
            print(f"Auto scale from ArUco marker {marker.marker_id if marker else '?'}: {mm_per_px:.6f} mm/px")
            return mm_per_px

    print("WARNING: No scale found. Using 1.0 mm/px. Set scale.mm_per_px before real measurement.")
    return 1.0


def _resolve_rois(frame, config: dict):
    roi_config = config["roi"]
    dynamic_roi = as_roi(roi_config.get("dynamic"))
    reference_roi = as_roi(roi_config.get("reference"))

    if dynamic_roi is None or reference_roi is None:
        aruco_config = config["scale"].get("aruco", {})
        auto_dynamic, auto_reference = aruco_rois_from_config(
            frame,
            roi_config=roi_config,
            dictionary_name=aruco_config.get("dictionary", "DICT_4X4_50"),
        )
        dynamic_roi = dynamic_roi or auto_dynamic
        reference_roi = reference_roi or auto_reference

    if dynamic_roi is None or reference_roi is None:
        mode = str(roi_config.get("mode", "assist")).lower()
        if mode in {"assist", "auto"}:
            print("Select ROIs in the pop-up windows.")
            dynamic_roi, reference_roi = select_rois(frame)
        else:
            raise ValueError("ROI config missing and assist mode is disabled.")

    return dynamic_roi, reference_roi


if __name__ == "__main__":
    raise SystemExit(main())
