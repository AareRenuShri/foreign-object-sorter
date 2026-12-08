"""Unsupervised Convolutional Patch Autoencoder for open-set foreign object detection.

Trained ONLY on normal gravel-and-belt frames. Any unseen contaminant
(glove scrap, bolt, rope, rubber seal) produces a localized high reconstruction
error spike in the spatial anomaly map, which is converted into bounding boxes
for downstream tracking and air-jet ejection.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


class GravelAutoencoder(nn.Module):
    """Lightweight convolutional autoencoder (~38K params) for edge anomaly scoring."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),   # 96x96
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),  # 48x48
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),  # 24x24
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),            # 48x48
            nn.Conv2d(32, 24, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),            # 96x96
            nn.Conv2d(24, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),            # 192x192
            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def compute_anomaly_map(inp: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """Compute smoothed per-pixel L2 reconstruction error map (H, W)."""
    diff = (inp[0] - recon[0]) ** 2
    err = np.mean(diff, axis=0).astype(np.float32)  # (H, W)
    # Ignore top/bottom side-rail borders (first & last 12 rows in 192px height)
    err[:12, :] = 0.0
    err[-12:, :] = 0.0
    err = cv2.GaussianBlur(err, (7, 7), 0)
    return err


def extract_anomaly_boxes(
    err_map: np.ndarray,
    pixel_threshold: float,
    frame_width: int,
    frame_height: int,
    min_area_px: int = 20,
) -> Tuple[List[Dict], float]:
    """Extract bounding boxes from localized high-error regions in the anomaly map."""
    h_map, w_map = err_map.shape
    max_score = float(np.max(err_map))
    mask = (err_map >= pixel_threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sx = frame_width / float(w_map)
    sy = frame_height / float(h_map)

    boxes: List[Dict] = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        if area < min_area_px:
            continue
        roi_err = err_map[y : y + h, x : x + w]
        peak = float(np.max(roi_err))
        score = min(0.99, 0.50 + 0.45 * (peak / max(pixel_threshold * 2.0, 1e-6)))
        boxes.append({
            "bbox": [x * sx, y * sy, (x + w) * sx, (y + h) * sy],
            "score": score,
            "cls_id": -1,
            "cls_name": "anomaly_unknown",
            "source": "anomaly",
            "peak_error": peak,
        })

    return boxes, max_score
