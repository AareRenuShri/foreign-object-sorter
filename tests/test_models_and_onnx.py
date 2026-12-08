"""Unit tests for detector, anomaly autoencoder, and ONNX decoding utilities."""

import numpy as np
import torch

from src.models.anomaly import GravelAutoencoder, compute_anomaly_map, extract_anomaly_boxes
from src.models.detector import TinyBeltDetector, decode_grid_predictions


def test_detector_forward_and_decode():
    model = TinyBeltDetector(num_classes=4, grid_size=12)
    x = torch.randn(1, 3, 192, 192)
    out = model(x)
    assert out.shape == (1, 9, 12, 12)

    # Inject a synthetic high-confidence detection at cell (gx=4, gy=6)
    raw = np.full((1, 9, 12, 12), -6.0, dtype=np.float32)
    raw[0, 0, 6, 4] = 5.0   # high obj_logit
    raw[0, 1, 6, 4] = 0.0   # tx -> 0.5
    raw[0, 2, 6, 4] = 0.0   # ty -> 0.5
    raw[0, 3, 6, 4] = -2.0  # tw
    raw[0, 4, 6, 4] = -2.0  # th
    raw[0, 7, 6, 4] = 4.0   # class 2 ("paper")

    boxes = decode_grid_predictions(raw, 320, 192, ("wood_chip", "plastic", "paper", "metal"), conf_threshold=0.45)
    assert len(boxes) == 1
    assert boxes[0]["cls_name"] == "paper"


def test_anomaly_autoencoder_and_localization():
    ae = GravelAutoencoder()
    x = torch.rand(1, 3, 192, 192)
    recon = ae(x)
    assert recon.shape == (1, 3, 192, 192)

    # Construct synthetic input vs recon with a bright localized anomaly patch
    inp = np.zeros((1, 3, 192, 192), dtype=np.float32)
    rec = np.zeros((1, 3, 192, 192), dtype=np.float32)
    inp[0, :, 80:105, 90:120] = 0.9
    err_map = compute_anomaly_map(inp, rec)
    boxes, peak = extract_anomaly_boxes(err_map, pixel_threshold=0.1, frame_width=320, frame_height=192)
    assert peak > 0.2
    assert len(boxes) == 1
    assert boxes[0]["cls_name"] == "anomaly_unknown"
