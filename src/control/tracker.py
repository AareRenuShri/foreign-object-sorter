"""Constant-velocity multi-object tracker and online belt-speed estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Track:
    """Tracked foreign object moving down the conveyor belt."""

    track_id: int
    cls_name: str
    source: str
    bbox: List[float]
    cx_px: float
    cy_px: float
    vx_px_s: float
    last_seen_t: float
    hits: int = 1
    missed: int = 0
    history: List[Tuple[float, float]] = field(default_factory=list)
    scheduled_to_fire: bool = False

    def predict_cx(self, t_s: float) -> float:
        return self.cx_px + self.vx_px_s * max(0.0, t_s - self.last_seen_t)

    def update(self, bbox: List[float], t_s: float, cls_name: str, source: str, frame_width: int = 320) -> None:
        x1, y1, x2, y2 = bbox
        new_cx = 0.5 * (x1 + x2)
        new_cy = 0.5 * (y1 + y2)
        is_clipped = (x1 <= 8.0) or (x2 >= frame_width - 8.0)
        self.bbox = bbox
        self.cx_px = new_cx
        self.cy_px = new_cy
        self.last_seen_t = t_s
        self.hits += 1
        self.missed = 0
        if not is_clipped:
            self.history.append((t_s, new_cx))
            if len(self.history) >= 3:
                t0, x0 = self.history[0]
                span = t_s - t0
                if span >= 0.08:
                    hist_vx = (new_cx - x0) / span
                    if 120.0 <= hist_vx <= 1200.0:
                        self.vx_px_s = hist_vx
        # Prefer supervised class label over generic anomaly label once available
        if source == "supervised" or self.source != "supervised":
            self.cls_name = cls_name
            self.source = source


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


class BeltObjectTracker:
    """Tracks foreign objects across frames using motion-predicted centroid + IoU matching."""

    def __init__(
        self,
        px_per_m: float = 800.0,
        nominal_speed_mps: float = 0.45,
        max_missed_frames: int = 5,
        max_centroid_dist_px: float = 55.0,
    ):
        self.px_per_m = px_per_m
        self.nominal_vx_px_s = nominal_speed_mps * px_per_m
        self.estimated_vx_px_s = self.nominal_vx_px_s
        self.max_missed_frames = max_missed_frames
        self.max_centroid_dist_px = max_centroid_dist_px
        self.tracks: List[Track] = []
        self._next_id = 1

    @property
    def estimated_belt_speed_mps(self) -> float:
        return self.estimated_vx_px_s / self.px_per_m

    def update(self, detections: List[Dict], t_s: float) -> List[Track]:
        """Associate detections at timestamp `t_s` with existing tracks."""
        matched_det = set()
        matched_trk = set()

        if self.tracks and detections:
            cost = np.full((len(self.tracks), len(detections)), 1e6, dtype=np.float32)
            for ti, trk in enumerate(self.tracks):
                pred_cx = trk.predict_cx(t_s)
                pred_cy = trk.cy_px
                # Shift previous bbox to predicted x for IoU check
                dx = pred_cx - trk.cx_px
                pred_bbox = [trk.bbox[0] + dx, trk.bbox[1], trk.bbox[2] + dx, trk.bbox[3]]
                for di, det in enumerate(detections):
                    db = det["bbox"]
                    dcx = 0.5 * (db[0] + db[2])
                    dcy = 0.5 * (db[1] + db[3])
                    dist = float(np.hypot(dcx - pred_cx, dcy - pred_cy))
                    iou = _bbox_iou(pred_bbox, db)
                    if dist <= self.max_centroid_dist_px or iou >= 0.15:
                        cost[ti, di] = dist - 25.0 * iou

            # Greedy assignment in ascending cost order
            pairs = []
            for ti in range(len(self.tracks)):
                for di in range(len(detections)):
                    if cost[ti, di] < 1e5:
                        pairs.append((float(cost[ti, di]), ti, di))
            pairs.sort()
            for _, ti, di in pairs:
                if ti in matched_trk or di in matched_det:
                    continue
                matched_trk.add(ti)
                matched_det.add(di)
                det = detections[di]
                self.tracks[ti].update(det["bbox"], t_s, det["cls_name"], det["source"])

        # Age unmatched tracks
        surviving: List[Track] = []
        for ti, trk in enumerate(self.tracks):
            if ti not in matched_trk:
                trk.missed += 1
            if trk.missed <= self.max_missed_frames:
                surviving.append(trk)
        self.tracks = surviving

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_det:
                continue
            b = det["bbox"]
            cx = 0.5 * (b[0] + b[2])
            cy = 0.5 * (b[1] + b[3])
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    cls_name=det["cls_name"],
                    source=det["source"],
                    bbox=b,
                    cx_px=cx,
                    cy_px=cy,
                    vx_px_s=self.estimated_vx_px_s,
                    last_seen_t=t_s,
                    history=[(t_s, cx)],
                )
            )
            self._next_id += 1

        # Update global belt speed estimate from unclipped mature tracks
        mature_speeds = [
            t.vx_px_s for t in self.tracks
            if t.hits >= 3 and 80.0 <= t.vx_px_s <= 1200.0 and 24.0 <= t.cx_px <= 296.0
        ]
        if mature_speeds:
            med_vx = float(np.median(mature_speeds))
            self.estimated_vx_px_s = 0.80 * self.estimated_vx_px_s + 0.20 * med_vx

        return self.tracks
