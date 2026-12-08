"""Latency-compensated air-jet ejection timing scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.control.tracker import Track


@dataclass
class EjectionCommand:
    """Scheduled solenoid valve actuation event."""

    track_id: int
    cls_name: str
    source: str
    y_m: float
    predicted_arrival_s: float
    fire_at_s: float
    pulse_duration_ms: float
    estimated_speed_mps: float
    fired: bool = False
    actual_fire_s: Optional[float] = None


class EjectionTimingController:
    """Schedules and dispatches timed air-jet valve commands downstream of the camera."""

    def __init__(
        self,
        nozzle_x_m: float = 0.56,
        px_per_m: float = 800.0,
        valve_actuation_delay_ms: float = 18.0,
        valve_pulse_duration_ms: float = 35.0,
        min_hits_to_fire: int = 2,
    ):
        self.nozzle_x_m = nozzle_x_m
        self.px_per_m = px_per_m
        self.valve_delay_s = valve_actuation_delay_ms / 1000.0
        self.pulse_duration_ms = valve_pulse_duration_ms
        self.half_pulse_s = (valve_pulse_duration_ms / 1000.0) * 0.5
        self.min_hits_to_fire = min_hits_to_fire

        self.commands: Dict[int, EjectionCommand] = {}
        self.fired_history: List[EjectionCommand] = []

    def compute_fire_time(
        self,
        x_m: float,
        t_capture_s: float,
        belt_speed_mps: float,
        pipeline_latency_s: float = 0.0,
    ) -> tuple[float, float]:
        """Compute (predicted_nozzle_arrival_s, valve_fire_timestamp_s).

        Centers the air-jet pulse midpoint on the object's arrival at `nozzle_x_m`,
        compensating for solenoid actuation delay and vision pipeline latency.
        """
        dist_m = self.nozzle_x_m - x_m
        travel_s = dist_m / max(belt_speed_mps, 0.05)
        t_arrival = t_capture_s + travel_s
        # Compensate solenoid actuation, half-pulse centering, vision latency, and half-frame readout lead
        t_fire = t_arrival - self.valve_delay_s - self.half_pulse_s - pipeline_latency_s - 0.016
        return t_arrival, t_fire

    def update_schedule(
        self,
        tracks: List[Track],
        t_now_s: float,
        global_speed_mps: float,
        pipeline_latency_s: float = 0.0,
    ) -> List[EjectionCommand]:
        """Update fire schedules for confirmed tracks and return commands due now."""
        for trk in tracks:
            if trk.hits < self.min_hits_to_fire:
                continue
            existing = self.commands.get(trk.track_id)
            if existing is not None and (existing.fired or trk.bbox[2] >= 314.0):
                continue

            x_m = trk.cx_px / self.px_per_m
            y_m = trk.cy_px / self.px_per_m
            # Blend track speed and global belt speed for stability
            trk_speed = trk.vx_px_s / self.px_per_m
            speed_mps = 0.15 * trk_speed + 0.85 * global_speed_mps if trk.hits >= 4 else global_speed_mps
            t_arrival, t_fire = self.compute_fire_time(
                x_m=x_m,
                t_capture_s=trk.last_seen_t,
                belt_speed_mps=speed_mps,
                pipeline_latency_s=pipeline_latency_s,
            )

            # Suppress duplicate schedules for the same physical object if track ID split
            if existing is None:
                is_dup = any(
                    abs(cmd.predicted_arrival_s - t_arrival) < 0.14 and abs(cmd.y_m - y_m) < 0.045
                    for cmd in self.commands.values()
                )
                if is_dup:
                    trk.scheduled_to_fire = True
                    continue

            self.commands[trk.track_id] = EjectionCommand(
                track_id=trk.track_id,
                cls_name=trk.cls_name,
                source=trk.source,
                y_m=y_m,
                predicted_arrival_s=t_arrival,
                fire_at_s=t_fire,
                pulse_duration_ms=self.pulse_duration_ms,
                estimated_speed_mps=speed_mps,
            )
            trk.scheduled_to_fire = True

        # Dispatch commands due within the upcoming frame interval (MCU handles sub-ms delay)
        due_now: List[EjectionCommand] = []
        for cmd in self.commands.values():
            if not cmd.fired and cmd.fire_at_s <= t_now_s + 0.034:
                cmd.fired = True
                cmd.actual_fire_s = max(t_now_s, cmd.fire_at_s)
                due_now.append(cmd)
                self.fired_history.append(cmd)

        return due_now

    def flush_remaining(self, t_end_s: float) -> List[EjectionCommand]:
        """Return any pending commands scheduled up to `t_end_s` (for post-FOV simulation)."""
        flushed: List[EjectionCommand] = []
        for cmd in sorted(self.commands.values(), key=lambda c: c.fire_at_s):
            if not cmd.fired and cmd.fire_at_s <= t_end_s:
                cmd.fired = True
                cmd.actual_fire_s = cmd.fire_at_s
                flushed.append(cmd)
                self.fired_history.append(cmd)
        return flushed
