"""Train GravelAutoencoder ONLY on normal gravel frames and export ONNX FP32 + INT8."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.anomaly import GravelAutoencoder, compute_anomaly_map
from src.models.export_onnx import export_model_to_onnx, quantize_onnx_int8
from src.sim.conveyor_sim import ConveyorSimulator


class GravelOnlyDataset(Dataset):
    def __init__(self, img_paths: List[Path], input_size: int = 192):
        self.img_paths = img_paths
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = cv2.imread(str(self.img_paths[idx]))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        arr = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
        return torch.from_numpy(arr)


def train_anomaly_and_export(root_dir: Path, epochs: int = 35, batch_size: int = 16) -> Dict:
    data_dir = root_dir / "artifacts" / "data"
    models_dir = root_dir / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "gravel_only" / "images").exists():
        sim = ConveyorSimulator(root_dir / "configs" / "system_config.json", seed=42)
        sim.generate_dataset(data_dir)

    all_imgs = sorted((data_dir / "gravel_only" / "images").glob("*.png"))
    split = int(0.8 * len(all_imgs))
    train_imgs, val_imgs = all_imgs[:split], all_imgs[split:]

    train_loader = DataLoader(GravelOnlyDataset(train_imgs), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(GravelOnlyDataset(val_imgs), batch_size=1, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = GravelAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon = model(x)
            loss = nn.functional.mse_loss(recon, x)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(x)
        if ep % 6 == 0 or ep == 1 or ep == epochs:
            print(f"[AnomalyAE] Epoch {ep:02d}/{epochs} | recon_mse={total / len(train_imgs):.5f}")

    model_cpu = GravelAutoencoder()
    model_cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    model_cpu.eval()

    # Calibrate anomaly threshold on held-out normal gravel frames
    normal_max_errors: List[float] = []
    with torch.no_grad():
        for x in val_loader:
            recon = model_cpu(x).numpy()
            err_map = compute_anomaly_map(x.numpy(), recon)
            normal_max_errors.append(float(np.max(err_map)))

    # Set pixel threshold slightly above the 95th percentile of max normal gravel error
    calibrated_thresh = float(np.percentile(normal_max_errors, 95) * 1.18)

    pt_path = models_dir / "anomaly.pt"
    torch.save(model_cpu.state_dict(), pt_path)
    fp32_path = export_model_to_onnx(model_cpu, models_dir / "anomaly_fp32.onnx", input_size=192)
    int8_path = quantize_onnx_int8(fp32_path, models_dir / "anomaly_int8.onnx", calib_images=val_imgs, input_size=192)

    meta = {
        "calibrated_pixel_threshold": calibrated_thresh,
        "normal_val_max_error_mean": float(np.mean(normal_max_errors)),
        "normal_val_max_error_p95": float(np.percentile(normal_max_errors, 95)),
    }
    with open(models_dir / "anomaly_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return {
        **meta,
        "fp32_onnx": str(fp32_path),
        "int8_onnx": str(int8_path),
        "fp32_size_kb": fp32_path.stat().st_size / 1024.0,
        "int8_size_kb": int8_path.stat().st_size / 1024.0,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = train_anomaly_and_export(root)
    print(json.dumps(res, indent=2))
