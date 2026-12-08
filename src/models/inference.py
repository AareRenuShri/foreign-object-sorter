"""Unified ONNX Runtime inference engine for detector + anomaly models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.models.anomaly import compute_anomaly_map, extract_anomaly_boxes
from src.models.detector import decode_grid_predictions, nms_boxes


class EdgeVisionEngine:
    """Runs ONNX Runtime inference for supervised detection and optional anomaly detection."""

    def __init__(
        self,
        detector_onnx_path: Path,
        class_names: Tuple[str, ...],
        anomaly_onnx_path: Optional[Path] = None,
        anomaly_threshold: float = 0.025,
        input_size: int = 192,
        conf_threshold: float = 0.45,
        nms_iou_threshold: float = 0.40,
        num_threads: int = 2,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.det_sess = ort.InferenceSession(str(detector_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.det_input = self.det_sess.get_inputs()[0].name
        self.class_names = class_names
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold

        self.anom_sess = None
        self.anom_input = None
        self.anomaly_threshold = anomaly_threshold
        if anomaly_onnx_path is not None and Path(anomaly_onnx_path).exists():
            self.anom_sess = ort.InferenceSession(str(anomaly_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.anom_input = self.anom_sess.get_inputs()[0].name

        # Warmup
        dummy = np.zeros((1, 3, input_size, input_size), dtype=np.float32)
        for _ in range(3):
            self.det_sess.run(None, {self.det_input: dummy})
            if self.anom_sess is not None:
                self.anom_sess.run(None, {self.anom_input: dummy})

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))[None, ...]

    def predict(self, frame_bgr: np.ndarray, use_anomaly: bool = True) -> Dict:
        h, w = frame_bgr.shape[:2]
        inp = self.preprocess(frame_bgr)

        t0 = time.perf_counter()
        det_out = self.det_sess.run(None, {self.det_input: inp})[0]
        t1 = time.perf_counter()

        sup_boxes = decode_grid_predictions(
            det_out,
            frame_width=w,
            frame_height=h,
            class_names=self.class_names,
            conf_threshold=self.conf_threshold,
            nms_iou_threshold=self.nms_iou_threshold,
        )

        anom_boxes: List[Dict] = []
        anom_ms = 0.0
        max_anom_score = 0.0
        if use_anomaly and self.anom_sess is not None:
            ta0 = time.perf_counter()
            recon = self.anom_sess.run(None, {self.anom_input: inp})[0]
            ta1 = time.perf_counter()
            anom_ms = (ta1 - ta0) * 1000.0
            err_map = compute_anomaly_map(inp, recon)
            anom_boxes, max_anom_score = extract_anomaly_boxes(
                err_map,
                pixel_threshold=self.anomaly_threshold,
                frame_width=w,
                frame_height=h,
            )

        # Merge supervised + anomaly boxes, keeping supervised label if overlapping
        merged = list(sup_boxes)
        for ab in anom_boxes:
            ax1, ay1, ax2, ay2 = ab["bbox"]
            overlaps = False
            for sb in sup_boxes:
                sx1, sy1, sx2, sy2 = sb["bbox"]
                ix1, iy1 = max(ax1, sx1), max(ay1, sy1)
                ix2, iy2 = min(ax2, sx2), min(ay2, sy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
                if inter / area_a > 0.25:
                    overlaps = True
                    break
            if not overlaps:
                merged.append(ab)

        merged = nms_boxes(merged, iou_threshold=self.nms_iou_threshold)
        det_ms = (t1 - t0) * 1000.0

        return {
            "detections": merged,
            "supervised_count": len(sup_boxes),
            "anomaly_count": len(anom_boxes),
            "detector_ms": det_ms,
            "anomaly_ms": anom_ms,
            "total_ms": det_ms + anom_ms,
            "max_anomaly_score": max_anom_score,
        }
