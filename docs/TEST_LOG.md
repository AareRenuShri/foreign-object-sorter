# Test & Benchmark Log

**Environment:** Python 3.14.7, PyTorch 2.15.0, ONNX 1.23.2, ONNX Runtime 1.32.0 (`CPUExecutionProvider`, 2 intra-op threads to simulate Raspberry Pi edge budget).

---

## 1. Automated Test Suite (`pytest -v`)

```
tests/test_e2e_pipeline.py::test_simulator_produces_frames_and_targets PASSED
tests/test_e2e_pipeline.py::test_e2e_nominal_ejection_hit_rate PASSED
tests/test_models_and_onnx.py::test_detector_forward_and_decode PASSED
tests/test_models_and_onnx.py::test_anomaly_autoencoder_and_localization PASSED
tests/test_tracker_and_timing.py::test_tracker_estimates_belt_speed PASSED
tests/test_tracker_and_timing.py::test_timing_compensates_valve_and_pipeline_latency PASSED
============================== 6 passed in 2.22s ===============================
```

---

## 2. Known-Class Detection Accuracy (`val` split, 284 GT objects)

| Model | Size (KB) | Precision | Recall | F1 | Miss Rate |
|---|---:|---:|---:|---:|---:|
| `detector_fp32.onnx` | 323.6 | 0.8939 | 0.7711 | 0.8280 | 22.89% |
| `detector_int8.onnx` | 108.4 | 0.8947 | 0.7782 | 0.8324 | 22.18% |

---

## 3. Edge Inference Latency & Throughput (192x192, 150 iterations)

| Pipeline | Mean (ms) | P95 (ms) | Throughput (FPS) |
|---|---:|---:|---:|
| `detector_fp32.onnx` | 0.813 | 0.864 | 1,229.3 |
| `detector_int8.onnx` | 0.398 | 0.416 | 2,510.5 |
| `detector_int8.onnx` + `anomaly_int8.onnx` | 2.277 | 0.428 (det) + 1.861 (anom) | 439.3 |

---

## 4. Open-Set Unseen Contaminants Experiment (`unseen_test`, 241 GT objects)

Unseen classes never present in supervised training: `glove_scrap`, `bolt`, `rope`, `rubber_seal`.

| Configuration | Precision | Recall | F1 | Miss Rate |
|---|---:|---:|---:|---:|
| Supervised Only (`detector_int8`) | 0.8873 | 0.5228 | 0.6580 | **47.72%** |
| Supervised + Gravel Anomaly AE (`hybrid_int8`) | 0.7989 | 0.5934 | 0.6810 | **40.66%** |

---

## 5. End-to-End Timed Ejection Hit Rate (12s Continuous Conveyor Runs)

Nozzle placed at `0.56 m` (`0.16 m` downstream of camera FOV right edge); solenoid actuation delay `18.0 ms`, air pulse `35.0 ms`, effective capture window `56 mm`.

| Stress Mode | True Speed (m/s) | Est. Speed (m/s) | GT Objects | Ejected Hits | Hit Rate | Mean Timing Error (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `normal` | 0.45 | 0.444 | 14 | 12 | **85.7%** | 16.81 |
| `low_light` | 0.45 | 0.412 | 14 | 13 | **92.9%** | 25.61 |
| `high_glare` | 0.45 | 0.423 | 14 | 9 | **64.3%** | 32.93 |
| `high_speed` | 0.72 | 0.670 | 14 | 13 | **92.9%** | 8.99 |
| `overlapping` | 0.45 | 0.438 | 44 | 33 | **75.0%** | 19.79 |
| `unseen_mixed` (Hybrid) | 0.45 | 0.436 | 14 | 13 | **92.9%** | 20.69 |
