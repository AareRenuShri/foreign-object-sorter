"""Train TinyBeltDetector on synthetic conveyor dataset and export ONNX FP32 + INT8."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.detector import TinyBeltDetector
from src.models.export_onnx import export_model_to_onnx, quantize_onnx_int8
from src.sim.conveyor_sim import KNOWN_CLASSES, ConveyorSimulator


class BeltDetectionDataset(Dataset):
    """Loads conveyor frames and encodes ground-truth boxes into a GxG target grid."""

    def __init__(self, manifest_path: Path, input_size: int = 192, grid_size: int = 12):
        with open(manifest_path, "r") as f:
            self.items = json.load(f)
        self.input_size = input_size
        self.grid_size = grid_size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.items[idx]
        img = cv2.imread(item["image"])
        h0, w0 = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1)))

        # Target tensor: (6, G, G) -> [obj, tx, ty, tw, th, cls_id]
        target = torch.zeros((6, self.grid_size, self.grid_size), dtype=torch.float32)
        for b in item["boxes"]:
            if b["cls_id"] < 0:
                continue
            x1, y1, x2, y2 = b["bbox"]
            cx_norm = ((x1 + x2) * 0.5) / w0
            cy_norm = ((y1 + y2) * 0.5) / h0
            bw_norm = np.clip((x2 - x1) / w0, 0.02, 0.80)
            bh_norm = np.clip((y2 - y1) / h0, 0.02, 0.80)

            gx = min(self.grid_size - 1, max(0, int(cx_norm * self.grid_size)))
            gy = min(self.grid_size - 1, max(0, int(cy_norm * self.grid_size)))
            tx = cx_norm * self.grid_size - gx
            ty = cy_norm * self.grid_size - gy

            target[0, gy, gx] = 1.0
            target[1, gy, gx] = tx
            target[2, gy, gx] = ty
            target[3, gy, gx] = bw_norm
            target[4, gy, gx] = bh_norm
            target[5, gy, gx] = float(b["cls_id"])

        return x, target


def compute_detection_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Grid YOLO-style multi-task loss: objectness + box regression + class CE."""
    obj_mask = target[:, 0] > 0.5
    pos_weight = torch.tensor([3.5], device=pred.device)
    obj_loss = nn.functional.binary_cross_entropy_with_logits(
        pred[:, 0], target[:, 0], pos_weight=pos_weight
    )

    if obj_mask.sum() > 0:
        pred_box = torch.sigmoid(pred[:, 1:5]).permute(0, 2, 3, 1)[obj_mask]
        tgt_box = target[:, 1:5].permute(0, 2, 3, 1)[obj_mask]
        box_loss = nn.functional.smooth_l1_loss(pred_box, tgt_box)

        pred_cls = pred[:, 5:].permute(0, 2, 3, 1)[obj_mask]
        tgt_cls = target[:, 5][obj_mask].long()
        cls_loss = nn.functional.cross_entropy(pred_cls, tgt_cls)
    else:
        box_loss = torch.tensor(0.0, device=pred.device)
        cls_loss = torch.tensor(0.0, device=pred.device)

    return obj_loss + 4.0 * box_loss + 1.5 * cls_loss


def train_and_export(root_dir: Path, epochs: int = 30, batch_size: int = 32, regenerate: bool = False) -> Dict:
    data_dir = root_dir / "artifacts" / "data"
    models_dir = root_dir / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if regenerate or not (data_dir / "train" / "annotations.json").exists():
        sim = ConveyorSimulator(root_dir / "configs" / "system_config.json", seed=42)
        sim.generate_dataset(data_dir)

    train_ds = BeltDetectionDataset(data_dir / "train" / "annotations.json")
    val_ds = BeltDetectionDataset(data_dir / "val" / "annotations.json")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = TinyBeltDetector(num_classes=len(KNOWN_CLASSES), grid_size=12).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = compute_detection_loss(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(x)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += float(compute_detection_loss(model(x), y).item()) * len(x)

        tr_loss /= len(train_ds)
        val_loss /= len(val_ds)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 6 == 0 or ep == 1 or ep == epochs:
            print(f"[Detector] Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

    model_cpu = TinyBeltDetector(num_classes=len(KNOWN_CLASSES), grid_size=12)
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()

    pt_path = models_dir / "detector.pt"
    torch.save(model_cpu.state_dict(), pt_path)

    fp32_path = export_model_to_onnx(model_cpu, models_dir / "detector_fp32.onnx", input_size=192)
    calib_imgs = sorted((data_dir / "val" / "images").glob("*.png"))
    int8_path = quantize_onnx_int8(fp32_path, models_dir / "detector_int8.onnx", calib_images=calib_imgs, input_size=192)

    return {
        "best_val_loss": best_val,
        "pt_path": str(pt_path),
        "fp32_onnx": str(fp32_path),
        "int8_onnx": str(int8_path),
        "fp32_size_kb": fp32_path.stat().st_size / 1024.0,
        "int8_size_kb": int8_path.stat().st_size / 1024.0,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = train_and_export(root)
    print(json.dumps(res, indent=2))
