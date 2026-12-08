# Engineering Bug Log

A chronological record of real bugs discovered and resolved during development and evaluation of the camera-guided foreign object sorter.

---

### BUG-001: Post-FOV Ejection Commands Dropped at Simulation End
- **Symptom:** Objects detected in the final 0.5 seconds of a conveyor run had valid `EjectionCommand` schedules (`fire_at_s > duration_s`), but were never marked `fired` when the video loop terminated, artificially lowering `ejection_hit_rate`.
- **Root Cause:** The physical nozzle is `0.16 m` downstream of the camera FOV right edge (`0.56 m` vs `0.40 m`), so objects seen near the end of the clip cross the nozzle ~355 ms after the last frame.
- **Fix:** Added `EjectionTimingController.flush_remaining(t_end_s)` to dispatch scheduled commands whose `fire_at_s` falls within the post-FOV travel window.

### BUG-002: Gravel False Positives Pulling Online Belt Speed Estimator Off-Nominal
- **Symptom:** In initial `normal` mode runs, `estimated_speed_mps` drifted to `0.321 m/s` (vs `0.45 m/s` true speed), causing `false_ejections = 28` and lowering ejection hit rate to `71.4%`.
- **Root Cause:** Training `TinyBeltDetector` with `pos_weight = 6.0` and `conf_threshold = 0.45` caused occasional transient false positives on bright gravel edges. When matched across frames, stationary/jittering gravel tracks biased the median belt speed downward.
- **Fix:** Lowered `pos_weight` to `3.5`, raised `conf_threshold` to `0.58`, tightened `nms_iou_threshold` to `0.35`, and constrained `mature_speeds` in `BeltObjectTracker` to forward-moving tracks (`hits >= 3`, `80 <= vx <= 1200 px/s`).

### BUG-003: Low-Light Domain Gap in Early Detector Training
- **Symptom:** Initial `low_light` stress test achieved only `14.3%` ejection hit rate (2/14 objects) because the detector had been trained mostly on nominal lighting frames.
- **Root Cause:** Only ~14% of training frames had lighting/glare perturbations, and `high_speed` motion blur was absent from training.
- **Fix:** Increased training dataset to 900 frames with 25% stress-augmented samples (`low_light`, `high_glare`, `high_speed` motion blur) and extended training to 30 epochs with cosine annealing.

### BUG-004: Anomaly Autoencoder Triggering on Belt Side Rails
- **Symptom:** `GravelAutoencoder` occasionally flagged the metallic top/bottom conveyor side rails as high-error anomalies.
- **Root Cause:** Sharp specular edges along the steel side rails (`y < 12 px` and `y > 180 px`) had higher L2 reconstruction error than the central rubber belt.
- **Fix:** Masked the static rail margins (`err[:12, :] = 0`, `err[-12:, :] = 0`) in `compute_anomaly_map()` and calibrated `calibrated_pixel_threshold` to `1.18x` the 95th percentile of held-out normal gravel frames.
