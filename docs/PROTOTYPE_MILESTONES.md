# Prototype acceptance checklist

Updated 2026-12-11. A runnable pipeline is available, but the requested 75%
target is not yet established by accepted detector and evaluation results.
Do not use test count or a single correct candidate as an accuracy percentage.

| Component | Current evidence | Remaining acceptance work |
|---|---|---|
| Business event | User agreed: box leaves truck; early pickup counts | Calibrate physical exit timing |
| Ground truth | Seven user-confirmed unloads EVT003-EVT009; context and two uncertainties retained | Resolve boundary ambiguity and exhaustive review coverage |
| Detection data | Three unique images, six existing boxes audited | Complete visible-box labels and obtain independent sessions |
| Detector | Template demo runs; custom nano ONNX adapter implemented | Train and validate actual small carton weights; verify export |
| Tracker | Motion/IoU association runs; unit checks pass | Resolve fragmentation and quantify identity continuity |
| Counter and storage | Directional finite-line rules and SQLite duplicate-write protection | Check missed/double events on representative recordings |
| Evaluation | Baseline recovers one of seven confirmed events; six known misses | Improve detector and score complete independent video ground truth |
| Runtime | Local short-clip processing measurements saved | Benchmark sustained performance on the target edge device |

Next sequence: complete annotation review, prepare independent training data,
train a nano detector, evaluate held-out counting performance, then benchmark
on the deployment device. Keep prototype milestones separate from production
requirements such as RTSP reconnects, frame freshness and camera health checks.
