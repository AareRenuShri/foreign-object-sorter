"""Production Raspberry Pi / edge runtime loop for camera-guided air-jet sorting.

Reads frames from a USB/CSI camera or video file, runs ONNX Runtime INT8 inference
(supervised + optional open-set anomaly), tracks objects, and dispatches timed
solenoid valve triggers over UART/USB serial to the microcontroller.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import cv2

from src.control.timing import EjectionTimingController
from src.control.tracker import BeltObjectTracker
from src.models.inference import EdgeVisionEngine
from src.sim.conveyor_sim import KNOWN_CLASSES


class SerialValveInterface:
    """Sends microsecond-timed fire pulses to Arduino/ESP32 (or logs in dry-run mode)."""

    def __init__(self, port: Optional[str] = None, baudrate: int = 115200):
        self.ser = None
        if port:
            try:
                import serial  # type: ignore
                self.ser = serial.Serial(port, baudrate, timeout=0.05)
            except Exception as exc:
                print(f"[SerialValve] Falling back to dry-run ({exc})")

    def fire(self, pulse_ms: float, delay_ms: float = 0.0, track_id: int = 0, cls_name: str = "") -> None:
        cmd = f"FIRE,{int(round(delay_ms))},{int(round(pulse_ms))},{track_id}\n"
        if self.ser is not None:
            self.ser.write(cmd.encode("ascii"))
        else:
            print(f"[VALVE DRY-RUN] {cmd.strip()} ({cls_name})")


def run_edge_loop(
    source: str,
    config_path: Path,
    models_dir: Path,
    serial_port: Optional[str] = None,
    use_anomaly: bool = True,
    max_frames: int = 0,
) -> None:
    with open(config_path, "r") as f:
        cfg = json.load(f)
    with open(models_dir / "anomaly_meta.json", "r") as f:
        anom_meta = json.load(f)

    engine = EdgeVisionEngine(
        detector_onnx_path=models_dir / "detector_int8.onnx",
        class_names=KNOWN_CLASSES,
        anomaly_onnx_path=(models_dir / "anomaly_int8.onnx") if use_anomaly else None,
        anomaly_threshold=anom_meta["calibrated_pixel_threshold"],
        conf_threshold=cfg["detector"]["conf_threshold"],
        nms_iou_threshold=cfg["detector"]["nms_iou_threshold"],
    )

    px_per_m = cfg["camera"]["frame_width"] / cfg["camera"]["fov_length_m"]
    tracker = BeltObjectTracker(
        px_per_m=px_per_m,
        nominal_speed_mps=cfg["conveyor"]["nominal_speed_mps"],
        max_missed_frames=cfg["tracker"]["max_missed_frames"],
        max_centroid_dist_px=cfg["tracker"]["max_centroid_dist_px"],
    )
    timing = EjectionTimingController(
        nozzle_x_m=cfg["conveyor"]["nozzle_x_m"],
        px_per_m=px_per_m,
        valve_actuation_delay_ms=cfg["conveyor"]["valve_actuation_delay_ms"],
        valve_pulse_duration_ms=cfg["conveyor"]["valve_pulse_duration_ms"],
        min_hits_to_fire=cfg["tracker"]["min_hits_to_fire"],
    )
    valve = SerialValveInterface(port=serial_port)

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    frame_idx = 0
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_now = time.perf_counter() - t_start
            pred = engine.predict(frame, use_anomaly=use_anomaly)
            tracks = tracker.update(pred["detections"], t_s=t_now)
            due = timing.update_schedule(
                tracks=tracks,
                t_now_s=t_now,
                global_speed_mps=tracker.estimated_belt_speed_mps,
                pipeline_latency_s=pred["total_ms"] / 1000.0,
            )
            for cmd in due:
                valve.fire(pulse_ms=cmd.pulse_duration_ms, track_id=cmd.track_id, cls_name=cmd.cls_name)
            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Edge AI Foreign Object Sorter Runtime")
    parser.add_argument("--source", default=str(root / "artifacts" / "demo_sorter.mp4"))
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--no-anomaly", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    run_edge_loop(
        source=args.source,
        config_path=root / "configs" / "system_config.json",
        models_dir=root / "artifacts" / "models",
        serial_port=args.serial_port,
        use_anomaly=not args.no_anomaly,
        max_frames=args.max_frames,
    )
