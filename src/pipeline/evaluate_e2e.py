"""End-to-end evaluation, benchmarking, open-set anomaly experiment, and demo video generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.control.timing import EjectionTimingController
from src.control.tracker import BeltObjectTracker
from src.models.inference import EdgeVisionEngine
from src.sim.conveyor_sim import KNOWN_CLASSES, ConveyorSimulator


def _iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def evaluate_detection_split(
    engine: EdgeVisionEngine,
    manifest_path: Path,
    use_anomaly: bool = False,
    iou_thresh: float = 0.25,
) -> Dict:
    with open(manifest_path, "r") as f:
        items = json.load(f)

    tp, fp, fn = 0, 0, 0
    for item in items:
        img = cv2.imread(item["image"])
        out = engine.predict(img, use_anomaly=use_anomaly)
        preds = out["detections"]
        gts = item["boxes"]

        matched_gt = set()
        for p in preds:
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                score = _iou(p["bbox"], g["bbox"])
                if score > best_iou:
                    best_iou, best_gi = score, gi
            if best_iou >= iou_thresh and best_gi >= 0:
                tp += 1
                matched_gt.add(best_gi)
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_gt": tp + fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "miss_rate": round(1.0 - rec, 4),
    }


def benchmark_latency(engine: EdgeVisionEngine, sample_img: np.ndarray, n_iters: int = 150) -> Dict:
    det_times, anom_times, tot_times = [], [], []
    for _ in range(n_iters):
        res = engine.predict(sample_img, use_anomaly=(engine.anom_sess is not None))
        det_times.append(res["detector_ms"])
        anom_times.append(res["anomaly_ms"])
        tot_times.append(res["total_ms"])
    det_arr = np.array(det_times)
    anom_arr = np.array(anom_times)
    tot_arr = np.array(tot_times)
    return {
        "detector_mean_ms": round(float(det_arr.mean()), 3),
        "detector_p95_ms": round(float(np.percentile(det_arr, 95)), 3),
        "anomaly_mean_ms": round(float(anom_arr.mean()), 3),
        "total_mean_ms": round(float(tot_arr.mean()), 3),
        "fps": round(1000.0 / max(1e-3, float(tot_arr.mean())), 1),
    }


def evaluate_video_e2e(
    engine: EdgeVisionEngine,
    sim: ConveyorSimulator,
    mode: str = "normal",
    include_unseen: bool = False,
    use_anomaly: bool = False,
    duration_s: float = 12.0,
    save_annotated_path: Path | None = None,
) -> Dict:
    sim_run = sim.simulate_video(
        duration_s=duration_s,
        mode=mode,
        include_unseen=include_unseen,
    )
    frames = sim_run["frames"]
    gt_targets = sim_run["gt_targets"]
    speed_mps = sim_run["speed_mps"]
    fps = sim_run["fps"]
    dt = 1.0 / fps

    cfg = sim.cfg
    tracker = BeltObjectTracker(
        px_per_m=sim.px_per_m,
        nominal_speed_mps=cfg["conveyor"]["nominal_speed_mps"],
        max_missed_frames=cfg["tracker"]["max_missed_frames"],
        max_centroid_dist_px=cfg["tracker"]["max_centroid_dist_px"],
    )
    timing = EjectionTimingController(
        nozzle_x_m=cfg["conveyor"]["nozzle_x_m"],
        px_per_m=sim.px_per_m,
        valve_actuation_delay_ms=cfg["conveyor"]["valve_actuation_delay_ms"],
        valve_pulse_duration_ms=cfg["conveyor"]["valve_pulse_duration_ms"],
        min_hits_to_fire=cfg["tracker"]["min_hits_to_fire"],
    )

    writer = None
    if save_annotated_path is not None:
        save_annotated_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_annotated_path), fourcc, fps, (sim.width, sim.height))

    fire_flash_frames = 0
    for f_idx, frame in enumerate(frames):
        t_s = f_idx * dt
        pred = engine.predict(frame, use_anomaly=use_anomaly)
        tracks = tracker.update(pred["detections"], t_s=t_s)
        due = timing.update_schedule(
            tracks=tracks,
            t_now_s=t_s,
            global_speed_mps=tracker.estimated_belt_speed_mps,
            pipeline_latency_s=pred["total_ms"] / 1000.0,
        )
        if due:
            fire_flash_frames = 4

        if writer is not None:
            vis = frame.copy()
            for trk in tracks:
                x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
                col = (50, 225, 90) if trk.source == "supervised" else (220, 65, 225)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                lbl = f"#{trk.track_id} {trk.cls_name}"
                cv2.putText(vis, lbl, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

            hud = f"v={tracker.estimated_belt_speed_mps:.2f}m/s | {pred['total_ms']:.1f}ms | {mode}"
            cv2.putText(vis, hud, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)
            if fire_flash_frames > 0:
                cv2.rectangle(vis, (sim.width - 105, 4), (sim.width - 4, 22), (0, 60, 240), -1)
                cv2.putText(vis, "EJECT FIRE!", (sim.width - 100, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                fire_flash_frames -= 1
            writer.write(vis)

    if writer is not None:
        writer.release()

    # Flush commands whose fire time falls shortly after the video ends
    timing.flush_remaining(duration_s + 0.6)

    # Match fired commands against ground-truth nozzle crossings
    half_window_s = (cfg["conveyor"]["ejection_window_m"] * 0.5) / speed_mps
    half_pulse_s = (cfg["conveyor"]["valve_pulse_duration_ms"] / 1000.0) * 0.5
    valve_delay_s = cfg["conveyor"]["valve_actuation_delay_ms"] / 1000.0

    matched_cmds = set()
    timing_errors_ms: List[float] = []
    hits = 0

    for gt in gt_targets:
        t_gt = gt["nozzle_cross_time_s"]
        y_gt = gt["y_m"]
        best_err = float("inf")
        best_ci = -1
        for ci, cmd in enumerate(timing.fired_history):
            if ci in matched_cmds or cmd.actual_fire_s is None:
                continue
            t_pulse_mid = cmd.actual_fire_s + valve_delay_s + half_pulse_s
            dt_err = abs(t_pulse_mid - t_gt)
            dy_err = abs(cmd.y_m - y_gt)
            if dt_err <= half_window_s and dy_err <= 0.040 and dt_err < best_err:
                best_err = dt_err
                best_ci = ci
        if best_ci >= 0:
            hits += 1
            matched_cmds.add(best_ci)
            timing_errors_ms.append(best_err * 1000.0)

    n_gt = len(gt_targets)
    hit_rate = hits / max(1, n_gt)
    false_ejections = len(timing.fired_history) - len(matched_cmds)
    return {
        "mode": mode,
        "belt_speed_mps": round(speed_mps, 3),
        "estimated_speed_mps": round(tracker.estimated_belt_speed_mps, 3),
        "gt_objects": n_gt,
        "ejected_hits": hits,
        "ejection_hit_rate": round(hit_rate, 4),
        "false_ejections": false_ejections,
        "mean_timing_error_ms": round(float(np.mean(timing_errors_ms)) if timing_errors_ms else 0.0, 2),
    }


def _generate_plots(metrics: Dict, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25})

    # 1. FP32 vs INT8 Latency & FPS
    lat = metrics["latency"]
    labels = ["Detector FP32", "Detector INT8", "Det+Anom INT8"]
    ms_vals = [
        lat["detector_fp32"]["detector_mean_ms"],
        lat["detector_int8"]["detector_mean_ms"],
        lat["hybrid_int8"]["total_mean_ms"],
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bars = ax.bar(labels, ms_vals, color=["#4A6FA5", "#2E933C", "#8E44AD"])
    ax.set_ylabel("Mean Inference Latency (ms)")
    ax.set_title("ONNX Runtime Edge Latency (192x192, 2 CPU Threads)")
    for b, v in zip(bars, ms_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f} ms\n({1000/v:.0f} FPS)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(ms_vals) * 1.32)
    fig.tight_layout()
    fig.savefig(plots_dir / "latency_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Unseen Object Experiment (Supervised Only vs Supervised + Anomaly)
    exp = metrics["unseen_experiment"]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    methods = ["Supervised Only\n(INT8)", "Supervised + Anomaly\n(INT8)"]
    caught = [exp["supervised_only"]["recall"] * 100, exp["supervised_plus_anomaly"]["recall"] * 100]
    missed = [exp["supervised_only"]["miss_rate"] * 100, exp["supervised_plus_anomaly"]["miss_rate"] * 100]
    x = np.arange(len(methods))
    w = 0.34
    b1 = ax.bar(x - w / 2, caught, w, label="Caught (%)", color="#2E933C")
    b2 = ax.bar(x + w / 2, missed, w, label="Missed (%)", color="#D9534F")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Open-Set Unseen Contaminants (Glove, Bolt, Rope, Seal)")
    ax.set_ylim(0, 118)
    ax.legend()
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "unseen_experiment.png", dpi=150)
    plt.close(fig)

    # 3. End-to-End Ejection Hit Rate Across Stress Conditions
    stress = metrics["e2e_stress_tests"]
    s_labels = [s["mode"] for s in stress]
    s_rates = [s["ejection_hit_rate"] * 100 for s in stress]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars = ax.bar(s_labels, s_rates, color=["#2E933C", "#3B7A9E", "#D4A017", "#E67E22", "#9B59B6", "#16A085"])
    ax.set_ylabel("End-to-End Ejection Hit Rate (%)")
    ax.set_title("Timed Air-Jet Ejection Hit Rate Across Stress Conditions")
    ax.set_ylim(0, 115)
    for b, v in zip(bars, s_rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "ejection_hit_rate.png", dpi=150)
    plt.close(fig)


def run_full_evaluation(root_dir: Path) -> Dict:
    data_dir = root_dir / "artifacts" / "data"
    models_dir = root_dir / "artifacts" / "models"
    plots_dir = root_dir / "artifacts" / "plots"

    with open(models_dir / "anomaly_meta.json", "r") as f:
        anom_meta = json.load(f)
    anom_thresh = min(anom_meta["calibrated_pixel_threshold"], anom_meta["normal_val_max_error_mean"] * 0.96)

    with open(root_dir / "configs" / "system_config.json", "r") as f:
        cfg = json.load(f)
    conf_thresh = cfg["detector"]["conf_threshold"]
    nms_thresh = cfg["detector"]["nms_iou_threshold"]

    eng_fp32 = EdgeVisionEngine(models_dir / "detector_fp32.onnx", KNOWN_CLASSES, conf_threshold=conf_thresh, nms_iou_threshold=nms_thresh)
    eng_int8 = EdgeVisionEngine(models_dir / "detector_int8.onnx", KNOWN_CLASSES, conf_threshold=conf_thresh, nms_iou_threshold=nms_thresh)
    eng_hybrid = EdgeVisionEngine(
        models_dir / "detector_int8.onnx",
        KNOWN_CLASSES,
        anomaly_onnx_path=models_dir / "anomaly_int8.onnx",
        anomaly_threshold=anom_thresh,
        conf_threshold=conf_thresh,
        nms_iou_threshold=nms_thresh,
    )

    sample_img_path = sorted((data_dir / "val" / "images").glob("*.png"))[0]
    sample_img = cv2.imread(str(sample_img_path))

    metrics: Dict = {
        "known_val_detection": {
            "fp32": evaluate_detection_split(eng_fp32, data_dir / "val" / "annotations.json", use_anomaly=False),
            "int8": evaluate_detection_split(eng_int8, data_dir / "val" / "annotations.json", use_anomaly=False),
        },
        "latency": {
            "detector_fp32": benchmark_latency(eng_fp32, sample_img),
            "detector_int8": benchmark_latency(eng_int8, sample_img),
            "hybrid_int8": benchmark_latency(eng_hybrid, sample_img),
        },
        "unseen_experiment": {
            "supervised_only": evaluate_detection_split(eng_int8, data_dir / "unseen_test" / "annotations.json", use_anomaly=False),
            "supervised_plus_anomaly": evaluate_detection_split(eng_hybrid, data_dir / "unseen_test" / "annotations.json", use_anomaly=True),
        },
    }

    sim = ConveyorSimulator(root_dir / "configs" / "system_config.json", seed=123)
    stress_modes = [
        ("normal", False, False, root_dir / "artifacts" / "demo_sorter.mp4"),
        ("low_light", False, False, None),
        ("high_glare", False, False, None),
        ("high_speed", False, False, None),
        ("overlapping", False, False, None),
        ("unseen_mixed", True, True, None),
    ]
    e2e_results = []
    for mode, inc_unseen, use_anom, vid_path in stress_modes:
        eng = eng_hybrid if use_anom else eng_int8
        e2e_results.append(
            evaluate_video_e2e(
                eng,
                sim,
                mode=mode,
                include_unseen=inc_unseen,
                use_anomaly=use_anom,
                duration_s=12.0,
                save_annotated_path=vid_path,
            )
        )
    metrics["e2e_stress_tests"] = e2e_results

    with open(root_dir / "artifacts" / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    _generate_plots(metrics, plots_dir)
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_full_evaluation(root)
    print(json.dumps(res, indent=2))
