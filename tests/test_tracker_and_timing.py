"""Unit tests for multi-object belt tracker and latency-compensated ejection timing."""

from src.control.timing import EjectionTimingController
from src.control.tracker import BeltObjectTracker


def test_tracker_estimates_belt_speed():
    px_per_m = 800.0
    true_speed_mps = 0.60  # 480 px/s -> 16 px/frame at 30fps
    tracker = BeltObjectTracker(px_per_m=px_per_m, nominal_speed_mps=0.45)

    dt = 1.0 / 30.0
    for i in range(10):
        t = i * dt
        cx = 40.0 + i * (true_speed_mps * px_per_m * dt)
        det = [{"bbox": [cx - 12, 80, cx + 12, 100], "score": 0.9, "cls_id": 0, "cls_name": "wood_chip", "source": "supervised"}]
        tracks = tracker.update(det, t_s=t)

    assert len(tracks) == 1
    assert tracks[0].hits == 10
    assert abs(tracker.estimated_belt_speed_mps - true_speed_mps) < 0.08


def test_timing_compensates_valve_and_pipeline_latency():
    ctrl = EjectionTimingController(
        nozzle_x_m=0.56,
        px_per_m=800.0,
        valve_actuation_delay_ms=18.0,
        valve_pulse_duration_ms=36.0,
    )
    t_arrival, t_fire = ctrl.compute_fire_time(
        x_m=0.31,
        t_capture_s=1.0,
        belt_speed_mps=0.50,
        pipeline_latency_s=0.004,
    )
    # Distance = 0.25m at 0.50 m/s -> 0.50s travel -> arrival at 1.50s
    assert abs(t_arrival - 1.50) < 1e-6
    # Midpoint of 36ms pulse = 18ms, valve delay = 18ms, pipeline = 4ms, half-frame readout = 16ms -> total lead = 56ms
    assert abs(t_fire - (1.50 - 0.018 - 0.018 - 0.004 - 0.016)) < 1e-6
