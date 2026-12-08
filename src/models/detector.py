"""Edge-optimized YOLO-nano-style grid detector for conveyor foreign objects.

Input:  (B, 3, 192, 192) RGB normalized to [0, 1]
Output: (B, 5 + C, 12, 12) raw predictions:
        [obj_logit, tx, ty, tw, th, cls_0, ..., cls_{C-1}]
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """MobileNet-style depthwise separable conv block (ONNX & INT8 friendly)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.dw(x)))
        x = self.act2(self.bn2(self.pw(x)))
        return x


class TinyBeltDetector(nn.Module):
    """Lightweight 12x12 grid object detector (~95K params) for Raspberry Pi / edge CPUs."""

    def __init__(self, num_classes: int = 4, grid_size: int = 12):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size

        # 192 -> 96 -> 48 -> 24 -> 12
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableConv(24, 48, stride=2),   # 48x48
            DepthwiseSeparableConv(48, 48, stride=1),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(48, 96, stride=2),   # 24x24
            DepthwiseSeparableConv(96, 96, stride=1),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(96, 144, stride=2),  # 12x12
            DepthwiseSeparableConv(144, 144, stride=1),
            DepthwiseSeparableConv(144, 144, stride=1),
        )
        self.head = nn.Conv2d(144, 5 + num_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def nms_boxes(boxes: List[Dict], iou_threshold: float = 0.40) -> List[Dict]:
    """Class-agnostic Non-Maximum Suppression on decoded detections."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)
    kept: List[Dict] = []
    while boxes:
        best = boxes.pop(0)
        kept.append(best)
        bx1, by1, bx2, by2 = best["bbox"]
        b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        remaining = []
        for other in boxes:
            ox1, oy1, ox2, oy2 = other["bbox"]
            ix1, iy1 = max(bx1, ox1), max(by1, oy1)
            ix2, iy2 = min(bx2, ox2), min(by2, oy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            o_area = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)
            union = b_area + o_area - inter
            iou = inter / union if union > 1e-6 else 0.0
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            center_dist = float(np.hypot(bcx - ocx, bcy - ocy))
            if iou < iou_threshold and center_dist >= 22.0:
                remaining.append(other)
        boxes = remaining
    return kept


def decode_grid_predictions(
    raw_out: np.ndarray,
    frame_width: int,
    frame_height: int,
    class_names: Tuple[str, ...],
    conf_threshold: float = 0.45,
    nms_iou_threshold: float = 0.40,
) -> List[Dict]:
    """Decode (1, 5+C, G, G) raw tensor into pixel-space bounding boxes."""
    pred = raw_out[0]  # (5+C, G, G)
    _, gh, gw = pred.shape
    obj_prob = _sigmoid(pred[0])
    tx = _sigmoid(pred[1])
    ty = _sigmoid(pred[2])
    tw = np.clip(_sigmoid(pred[3]), 0.02, 0.80)
    th = np.clip(_sigmoid(pred[4]), 0.02, 0.80)
    cls_logits = np.transpose(pred[5:], (1, 2, 0))  # (G, G, C)
    cls_probs = _softmax(cls_logits, axis=-1)

    dets: List[Dict] = []
    ys, xs = np.where(obj_prob >= conf_threshold)
    for gy, gx in zip(ys, xs):
        c_id = int(np.argmax(cls_probs[gy, gx]))
        c_prob = float(cls_probs[gy, gx, c_id])
        score = float(obj_prob[gy, gx]) * (0.5 + 0.5 * c_prob)
        if score < conf_threshold:
            continue
        cx = (gx + float(tx[gy, gx])) / gw * frame_width
        cy = (gy + float(ty[gy, gx])) / gh * frame_height
        bw = float(tw[gy, gx]) * frame_width
        bh = float(th[gy, gx]) * frame_height
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(float(frame_width - 1), cx + bw / 2.0)
        y2 = min(float(frame_height - 1), cy + bh / 2.0)
        dets.append({
            "bbox": [x1, y1, x2, y2],
            "score": score,
            "cls_id": c_id,
            "cls_name": class_names[c_id],
            "source": "supervised",
        })

    return nms_boxes(dets, iou_threshold=nms_iou_threshold)
