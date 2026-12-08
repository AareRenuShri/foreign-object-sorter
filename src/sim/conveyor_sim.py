"""Synthetic industrial conveyor belt simulator for gravel & foreign-object sorting.

Generates realistic frames with:
- Textured moving rubber belt + side rails
- Dense natural gravel pebbles ("good" material)
- 4 known foreign object classes: wood_chip, plastic, paper, metal
- 4 unseen novel classes (for open-set anomaly experiments): glove_scrap, bolt, rope, rubber_seal
- Stress-test modes: normal, low_light, high_glare, high_speed, overlapping
- Ground-truth bounding boxes & exact nozzle-crossing timestamps for end-to-end hit-rate evaluation
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

KNOWN_CLASSES = ("wood_chip", "plastic", "paper", "metal")
UNSEEN_CLASSES = ("glove_scrap", "bolt", "rope", "rubber_seal")


@dataclass
class BeltObject:
    """Represents a physical object riding on the conveyor belt."""

    obj_id: int
    cls_name: str
    is_foreign: bool
    is_unseen: bool
    x_m: float  # longitudinal position from camera FOV left edge (meters)
    y_m: float  # lateral position across belt (meters)
    w_m: float
    h_m: float
    angle_deg: float
    seed: int
    nozzle_cross_time_s: Optional[float] = None


@dataclass
class FrameAnnotation:
    """Ground-truth annotations for a single rendered frame."""

    frame_idx: int
    timestamp_s: float
    boxes: List[Dict] = field(default_factory=list)


class ConveyorSimulator:
    """Simulates a moving gravel conveyor belt and renders camera frames."""

    def __init__(self, config_path: Optional[Path] = None, seed: int = 42):
        if config_path is None:
            config_path = Path(__file__).resolve().parents[2] / "configs" / "system_config.json"
        with open(config_path, "r") as f:
            self.cfg = json.load(f)

        self.width: int = self.cfg["camera"]["frame_width"]
        self.height: int = self.cfg["camera"]["frame_height"]
        self.fps: int = self.cfg["camera"]["fps"]
        self.fov_length_m: float = self.cfg["camera"]["fov_length_m"]
        self.fov_width_m: float = self.cfg["camera"]["fov_width_m"]
        self.px_per_m: float = self.width / self.fov_length_m
        self.nozzle_x_m: float = self.cfg["conveyor"]["nozzle_x_m"]
        self.ejection_window_m: float = self.cfg["conveyor"]["ejection_window_m"]

        self.rng = np.random.default_rng(seed)
        self._base_belt = self._build_belt_texture()

    def _build_belt_texture(self) -> np.ndarray:
        """Pre-render a tileable dark rubber belt texture."""
        h, w = self.height, self.width * 2
        belt = np.full((h, w, 3), (38, 40, 42), dtype=np.uint8)
        noise = self.rng.integers(-6, 7, size=(h, w, 1), dtype=np.int16)
        belt = np.clip(belt.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Subtle chevron/rib marks every 64 px
        for x in range(0, w, 64):
            cv2.line(belt, (x, 12), (x + 10, h // 2), (48, 50, 53), 1)
            cv2.line(belt, (x + 10, h // 2), (x, h - 12), (48, 50, 53), 1)
        # Top and bottom steel side rails
        cv2.rectangle(belt, (0, 0), (w, 10), (72, 75, 80), -1)
        cv2.rectangle(belt, (0, h - 10), (w, h), (72, 75, 80), -1)
        return belt

    def _draw_gravel_pebble(self, img: np.ndarray, cx: int, cy: int, r: int, rng: np.random.Generator) -> None:
        n_pts = int(rng.integers(5, 9))
        angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_pts))
        radii = rng.uniform(0.65 * r, 1.15 * r, size=n_pts)
        pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=1).astype(np.int32)
        base = int(rng.integers(78, 132))
        tint = (
            int(np.clip(base + rng.integers(-12, 10), 40, 170)),
            int(np.clip(base + rng.integers(-8, 10), 40, 170)),
            int(np.clip(base + rng.integers(-6, 14), 40, 175)),
        )
        # Shadow
        cv2.fillPoly(img, [pts + np.array([[2, 2]], dtype=np.int32)], (24, 25, 26))
        cv2.fillPoly(img, [pts], tint)
        cv2.polylines(img, [pts], True, (min(tint[0] + 18, 255), min(tint[1] + 18, 255), min(tint[2] + 18, 255)), 1)

    def _draw_foreign_object(self, img: np.ndarray, obj: BeltObject) -> Optional[Tuple[int, int, int, int]]:
        cx = int(round(obj.x_m * self.px_per_m))
        cy = int(round(obj.y_m * self.px_per_m))
        pw = max(10, int(round(obj.w_m * self.px_per_m)))
        ph = max(8, int(round(obj.h_m * self.px_per_m)))
        if cx + pw < 0 or cx - pw > self.width:
            return None

        local_rng = np.random.default_rng(obj.seed)
        patch_sz = max(pw, ph) * 2 + 12
        canvas = np.zeros((patch_sz, patch_sz, 4), dtype=np.uint8)
        mid = patch_sz // 2

        if obj.cls_name == "wood_chip":
            pts = np.array([
                [mid - pw // 2, mid - ph // 2 + 2],
                [mid + pw // 2 - 2, mid - ph // 2],
                [mid + pw // 2, mid + ph // 2 - 1],
                [mid - pw // 2 + 3, mid + ph // 2],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (55, 118, 175, 255))
            for g in range(-ph // 3, ph // 3 + 1, 3):
                cv2.line(canvas, (mid - pw // 2 + 2, mid + g), (mid + pw // 2 - 2, mid + g), (40, 90, 145, 255), 1)

        elif obj.cls_name == "plastic":
            color_choices = [(220, 150, 30, 255), (45, 65, 225, 255), (60, 200, 75, 255)]
            col = color_choices[int(local_rng.integers(0, len(color_choices)))]
            angles = np.sort(local_rng.uniform(0, 2 * np.pi, 7))
            rx = local_rng.uniform(0.35 * pw, 0.58 * pw, 7)
            ry = local_rng.uniform(0.35 * ph, 0.58 * ph, 7)
            pts = np.stack([mid + rx * np.cos(angles), mid + ry * np.sin(angles)], axis=1).astype(np.int32)
            cv2.fillPoly(canvas, [pts], col)
            cv2.polylines(canvas, [pts], True, (245, 245, 245, 255), 1)

        elif obj.cls_name == "paper":
            pts = np.array([
                [mid - pw // 2, mid - ph // 2],
                [mid + pw // 2, mid - ph // 2 + 3],
                [mid + pw // 2 - 3, mid + ph // 2],
                [mid - pw // 2 + 2, mid + ph // 2 - 2],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (222, 226, 232, 255))
            cv2.line(canvas, (mid - pw // 3, mid - ph // 3), (mid + pw // 3, mid + ph // 3), (185, 190, 195, 255), 1)

        elif obj.cls_name == "metal":
            cv2.rectangle(canvas, (mid - pw // 2, mid - ph // 2), (mid + pw // 2, mid + ph // 2), (195, 202, 210, 255), -1)
            cv2.rectangle(canvas, (mid - pw // 2, mid - ph // 2), (mid + pw // 2, mid + ph // 2), (245, 248, 252, 255), 1)
            cv2.line(canvas, (mid - pw // 2 + 2, mid - ph // 2 + 2), (mid + pw // 2 - 2, mid - ph // 2 + 2), (255, 255, 255, 255), 2)

        elif obj.cls_name == "glove_scrap":
            # Unseen class 1: bright nitrile purple/magenta finger scrap
            pts = np.array([
                [mid - pw // 2, mid - ph // 3],
                [mid + pw // 3, mid - ph // 2],
                [mid + pw // 2, mid + ph // 4],
                [mid - pw // 4, mid + ph // 2],
            ], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (185, 70, 165, 255))
            cv2.polylines(canvas, [pts], True, (220, 120, 205, 255), 1)

        elif obj.cls_name == "bolt":
            # Unseen class 2: hex head + dark threaded shaft
            cv2.rectangle(canvas, (mid - pw // 2, mid - 3), (mid + pw // 4, mid + 3), (110, 125, 140, 255), -1)
            for tx in range(mid - pw // 2 + 2, mid + pw // 4, 3):
                cv2.line(canvas, (tx, mid - 3), (tx, mid + 3), (60, 68, 75, 255), 1)
            cv2.rectangle(canvas, (mid + pw // 4, mid - ph // 2), (mid + pw // 2, mid + ph // 2), (165, 175, 185, 255), -1)

        elif obj.cls_name == "rope":
            # Unseen class 3: twisted bright yellow/orange rope curve
            pts = np.array([
                [mid - pw // 2, mid + ph // 4],
                [mid - pw // 6, mid - ph // 3],
                [mid + pw // 6, mid + ph // 3],
                [mid + pw // 2, mid - ph // 4],
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (30, 195, 245, 255), 5)
            cv2.polylines(canvas, [pts], False, (20, 130, 190, 255), 1)

        elif obj.cls_name == "rubber_seal":
            # Unseen class 4: thick dark-red/black O-ring arc
            r_outer = max(7, min(pw, ph) // 2)
            cv2.circle(canvas, (mid, mid), r_outer, (35, 35, 190, 255), 4)
            cv2.circle(canvas, (mid, mid), r_outer - 1, (25, 25, 30, 255), 2)

        # Rotate patch
        M = cv2.getRotationMatrix2D((mid, mid), obj.angle_deg, 1.0)
        rot = cv2.warpAffine(canvas, M, (patch_sz, patch_sz))
        alpha = rot[:, :, 3] > 20
        ys, xs = np.where(alpha)
        if len(xs) == 0:
            return None

        x0 = cx - mid
        y0 = cy - mid
        # Composite onto belt image
        for dy, dx in zip(ys, xs):
            iy, ix = y0 + int(dy), x0 + int(dx)
            if 0 <= iy < self.height and 0 <= ix < self.width:
                img[iy, ix] = rot[dy, dx, :3]

        bx1 = max(0, int(x0 + xs.min()))
        by1 = max(0, int(y0 + ys.min()))
        bx2 = min(self.width - 1, int(x0 + xs.max()))
        by2 = min(self.height - 1, int(y0 + ys.max()))
        if bx2 - bx1 < 4 or by2 - by1 < 4:
            return None
        return (bx1, by1, bx2, by2)

    def _apply_stress_effects(self, img: np.ndarray, mode: str, speed_mps: float) -> np.ndarray:
        out = img.copy()
        if mode == "low_light":
            out = np.clip(out.astype(np.float32) * 0.48 + self.rng.normal(0, 6.0, out.shape), 0, 255).astype(np.uint8)
        elif mode == "high_glare":
            glare = np.zeros_like(out, dtype=np.float32)
            gx = int(self.rng.integers(self.width // 4, 3 * self.width // 4))
            cv2.rectangle(glare, (gx - 28, 10), (gx + 28, self.height - 10), (90, 90, 85), -1)
            glare = cv2.GaussianBlur(glare, (35, 35), 0)
            out = np.clip(out.astype(np.float32) + glare, 0, 255).astype(np.uint8)
        elif mode == "high_speed" or speed_mps > 0.60:
            # Horizontal motion blur kernel
            k = 7
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
        return out

    def render_frame(
        self,
        belt_offset_px: int,
        gravel_items: List[Tuple[float, float, int, int]],
        foreign_objects: List[BeltObject],
        mode: str = "normal",
        speed_mps: float = 0.45,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """Render a single conveyor frame and return (BGR image, bounding boxes)."""
        offset = belt_offset_px % self.width
        img = self._base_belt[:, offset : offset + self.width].copy()

        # Draw gravel pebbles
        for gx_m, gy_m, gr, gseed in gravel_items:
            cx = int(round(gx_m * self.px_per_m))
            cy = int(round(gy_m * self.px_per_m))
            if -12 <= cx <= self.width + 12:
                self._draw_gravel_pebble(img, cx, cy, gr, np.random.default_rng(gseed))

        # Draw foreign objects
        boxes: List[Dict] = []
        for obj in foreign_objects:
            bbox = self._draw_foreign_object(img, obj)
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                cls_id = KNOWN_CLASSES.index(obj.cls_name) if obj.cls_name in KNOWN_CLASSES else -1
                boxes.append({
                    "obj_id": obj.obj_id,
                    "cls_name": obj.cls_name,
                    "cls_id": cls_id,
                    "is_unseen": obj.is_unseen,
                    "bbox": [x1, y1, x2, y2],
                })

        img = self._apply_stress_effects(img, mode=mode, speed_mps=speed_mps)
        return img, boxes

    def generate_dataset(
        self,
        out_dir: Path,
        n_gravel_only: int = 240,
        n_train: int = 900,
        n_val: int = 140,
        n_unseen_test: int = 120,
    ) -> Dict[str, Path]:
        """Generate labeled datasets for supervised training, anomaly training, and unseen testing."""
        out_dir = Path(out_dir)
        splits = {
            "gravel_only": (n_gravel_only, "gravel_only"),
            "train": (n_train, "known"),
            "val": (n_val, "known"),
            "unseen_test": (n_unseen_test, "unseen"),
        }
        paths: Dict[str, Path] = {}

        obj_counter = 1
        for split_name, (count, kind) in splits.items():
            split_dir = out_dir / split_name
            img_dir = split_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            manifest = []

            for i in range(count):
                n_pebbles = int(self.rng.integers(28, 48))
                gravel = [
                    (
                        float(self.rng.uniform(0.01, self.fov_length_m - 0.01)),
                        float(self.rng.uniform(0.02, self.fov_width_m - 0.02)),
                        int(self.rng.integers(5, 11)),
                        int(self.rng.integers(0, 1000000)),
                    )
                    for _ in range(n_pebbles)
                ]
                foreign: List[BeltObject] = []
                if kind in ("known", "unseen"):
                    n_foreign = int(self.rng.integers(1, 4))
                    pool = KNOWN_CLASSES if kind == "known" else UNSEEN_CLASSES
                    for _ in range(n_foreign):
                        cls_name = str(self.rng.choice(pool))
                        foreign.append(
                            BeltObject(
                                obj_id=obj_counter,
                                cls_name=cls_name,
                                is_foreign=True,
                                is_unseen=(kind == "unseen"),
                                x_m=float(self.rng.uniform(0.04, self.fov_length_m - 0.04)),
                                y_m=float(self.rng.uniform(0.035, self.fov_width_m - 0.035)),
                                w_m=float(self.rng.uniform(0.022, 0.044)),
                                h_m=float(self.rng.uniform(0.016, 0.032)),
                                angle_deg=float(self.rng.uniform(-65, 65)),
                                seed=int(self.rng.integers(0, 1000000)),
                            )
                        )
                        obj_counter += 1

                mode = "normal"
                if kind == "known" and i % 4 == 0:
                    mode = str(self.rng.choice(["low_light", "high_glare", "high_speed"]))

                img, boxes = self.render_frame(
                    belt_offset_px=int(self.rng.integers(0, self.width)),
                    gravel_items=gravel,
                    foreign_objects=foreign,
                    mode=mode,
                )
                img_path = img_dir / f"{split_name}_{i:04d}.png"
                cv2.imwrite(str(img_path), img)
                manifest.append({"image": str(img_path), "boxes": boxes})

            ann_path = split_dir / "annotations.json"
            with open(ann_path, "w") as f:
                json.dump(manifest, f, indent=2)
            paths[split_name] = split_dir

        return paths

    def simulate_video(
        self,
        out_video_path: Optional[Path] = None,
        duration_s: float = 12.0,
        speed_mps: Optional[float] = None,
        mode: str = "normal",
        include_unseen: bool = False,
        spawn_interval_s: float = 0.75,
    ) -> Dict:
        """Simulate a continuous conveyor run and return frames + ground-truth nozzle crossings."""
        if speed_mps is None:
            speed_mps = self.cfg["conveyor"]["nominal_speed_mps"]
        if mode == "high_speed":
            speed_mps = self.cfg["conveyor"]["nominal_speed_mps"] * 1.60

        dt = 1.0 / self.fps
        n_frames = int(round(duration_s * self.fps))

        # Populate continuous stream of gravel pebbles
        total_belt_m = speed_mps * duration_s + self.nozzle_x_m + 0.5
        n_gravel = int(total_belt_m * 110)
        gravel_stream = [
            [
                float(self.rng.uniform(-total_belt_m + self.fov_length_m, self.fov_length_m)),
                float(self.rng.uniform(0.02, self.fov_width_m - 0.02)),
                int(self.rng.integers(5, 11)),
                int(self.rng.integers(0, 1000000)),
            ]
            for _ in range(n_gravel)
        ]

        # Schedule foreign objects entering at x = -0.02 m
        foreign_objects: List[BeltObject] = []
        t_spawn = 0.25
        obj_id = 1
        while t_spawn < duration_s - 1.5:
            n_here = 2 if (mode == "overlapping" and obj_id % 2 == 1) else 1
            for j in range(n_here):
                pool = (KNOWN_CLASSES + UNSEEN_CLASSES) if include_unseen else KNOWN_CLASSES
                cls_name = str(self.rng.choice(pool))
                x_init = -0.02 - t_spawn * speed_mps - j * 0.028
                y_init = float(self.rng.uniform(0.04, self.fov_width_m - 0.04))
                # Exact time when object center reaches nozzle_x_m
                t_cross = (self.nozzle_x_m - x_init) / speed_mps
                foreign_objects.append(
                    BeltObject(
                        obj_id=obj_id,
                        cls_name=cls_name,
                        is_foreign=True,
                        is_unseen=(cls_name in UNSEEN_CLASSES),
                        x_m=x_init,
                        y_m=y_init,
                        w_m=float(self.rng.uniform(0.024, 0.042)),
                        h_m=float(self.rng.uniform(0.018, 0.030)),
                        angle_deg=float(self.rng.uniform(-55, 55)),
                        seed=int(self.rng.integers(0, 1000000)),
                        nozzle_cross_time_s=t_cross,
                    )
                )
                obj_id += 1
            t_spawn += spawn_interval_s * (0.65 if mode == "overlapping" else 1.0)

        writer = None
        if out_video_path is not None:
            out_video_path = Path(out_video_path)
            out_video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_video_path), fourcc, self.fps, (self.width, self.height))

        frames: List[np.ndarray] = []
        frame_annotations: List[FrameAnnotation] = []
        belt_offset_px = 0

        for f_idx in range(n_frames):
            t = f_idx * dt
            belt_offset_px = int(round(t * speed_mps * self.px_per_m))

            active_gravel = []
            for g in gravel_stream:
                gx_now = g[0] + t * speed_mps
                if -0.03 <= gx_now <= self.fov_length_m + 0.03:
                    active_gravel.append((gx_now, g[1], g[2], g[3]))

            active_foreign: List[BeltObject] = []
            for obj in foreign_objects:
                # Temporarily compute current x_m without mutating original initial x_m
                x_now = obj.x_m + t * speed_mps
                if -0.05 <= x_now <= self.fov_length_m + 0.05:
                    active_foreign.append(
                        BeltObject(
                            obj_id=obj.obj_id,
                            cls_name=obj.cls_name,
                            is_foreign=True,
                            is_unseen=obj.is_unseen,
                            x_m=x_now,
                            y_m=obj.y_m,
                            w_m=obj.w_m,
                            h_m=obj.h_m,
                            angle_deg=obj.angle_deg,
                            seed=obj.seed,
                            nozzle_cross_time_s=obj.nozzle_cross_time_s,
                        )
                    )

            img, boxes = self.render_frame(
                belt_offset_px=belt_offset_px,
                gravel_items=active_gravel,
                foreign_objects=active_foreign,
                mode=mode,
                speed_mps=speed_mps,
            )
            frames.append(img)
            frame_annotations.append(FrameAnnotation(frame_idx=f_idx, timestamp_s=t, boxes=boxes))
            if writer is not None:
                writer.write(img)

        if writer is not None:
            writer.release()

        gt_targets = [
            {
                "obj_id": o.obj_id,
                "cls_name": o.cls_name,
                "is_unseen": o.is_unseen,
                "y_m": o.y_m,
                "nozzle_cross_time_s": o.nozzle_cross_time_s,
            }
            for o in foreign_objects
            if o.nozzle_cross_time_s is not None and o.nozzle_cross_time_s <= duration_s + 0.5
        ]

        return {
            "frames": frames,
            "annotations": frame_annotations,
            "gt_targets": gt_targets,
            "speed_mps": speed_mps,
            "fps": self.fps,
            "mode": mode,
        }
