"""ONNX FP32 export and INT8 dynamic/static quantization for edge deployment."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import onnx
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static


class BeltCalibrationReader(CalibrationDataReader):
    """Feeds representative belt frames for static INT8 QDQ quantization."""

    def __init__(self, image_paths: List[Path], input_name: str, input_size: int = 192):
        self.image_paths = image_paths[:64]
        self.input_name = input_name
        self.input_size = input_size
        self.idx = 0

    def get_next(self) -> Optional[dict]:
        if self.idx >= len(self.image_paths):
            return None
        img = cv2.imread(str(self.image_paths[self.idx]))
        self.idx += 1
        if img is None:
            return self.get_next()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_size, self.input_size)).astype(np.float32) / 255.0
        tensor = np.transpose(img, (2, 0, 1))[None, ...]
        return {self.input_name: tensor}


def export_model_to_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    input_size: int = 192,
    input_name: str = "input",
    output_name: str = "output",
) -> Path:
    """Export a PyTorch vision model to ONNX FP32 and verify with onnx.checker."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamo=False,
    )
    loaded = onnx.load(str(onnx_path))
    onnx.checker.check_model(loaded)
    return onnx_path


def quantize_onnx_int8(
    fp32_path: Path,
    int8_path: Path,
    calib_images: Optional[List[Path]] = None,
    input_size: int = 192,
) -> Path:
    """Quantize an FP32 ONNX model to INT8 (static QDQ if calibration images given, else dynamic)."""
    fp32_path = Path(fp32_path)
    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)

    if calib_images:
        model = onnx.load(str(fp32_path))
        input_name = model.graph.input[0].name
        reader = BeltCalibrationReader(calib_images, input_name=input_name, input_size=input_size)
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    else:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
    return int8_path
