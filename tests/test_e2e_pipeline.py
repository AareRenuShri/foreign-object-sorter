"""Integration test for simulator and end-to-end ejection hit rate."""

from pathlib import Path

import pytest

from src.models.inference import EdgeVisionEngine
from src.pipeline.evaluate_e2e import evaluate_video_e2e
from src.sim.conveyor_sim import KNOWN_CLASSES, ConveyorSimulator


def test_simulator_produces_frames_and_targets():
    root = Path(__file__).resolve().parents[1]
    sim = ConveyorSimulator(root / "configs" / "system_config.json", seed=7)
    res = sim.simulate_video(duration_s=3.0, mode="normal")
    assert len(res["frames"]) == 90
    assert len(res["gt_targets"]) >= 2


def test_e2e_nominal_ejection_hit_rate():
    root = Path(__file__).resolve().parents[1]
    int8_path = root / "artifacts" / "models" / "detector_int8.onnx"
    if not int8_path.exists():
        pytest.skip("detector_int8.onnx not yet trained")

    sim = ConveyorSimulator(root / "configs" / "system_config.json", seed=99)
    eng = EdgeVisionEngine(
        int8_path,
        KNOWN_CLASSES,
        conf_threshold=sim.cfg["detector"]["conf_threshold"],
        nms_iou_threshold=sim.cfg["detector"]["nms_iou_threshold"],
    )
    res = evaluate_video_e2e(eng, sim, mode="normal", duration_s=8.0)
    assert res["ejection_hit_rate"] >= 0.80
