# Box unloading prototype

## What runs now
An offline CPU pipeline reads dock.mp4, proposes carton-like regions,
associates detections into tracks, emits directional gate-crossing candidates,
writes a SQLite ledger and CSVs, and saves an annotated video and timing report.
It disables counting after frame 68. Original video, practice labels and
ground-truth files are not modified by the runner.

The default template backend is an EXPERIMENTAL multi-scale appearance matcher
using the existing carton crop from frame 18. That reference is from the SAME
CLIP, so the run is a demonstration, not independent accuracy validation.
It has no trained AI weights and can detect background or miss boxes.
The optional --backend contours baseline merges similarly coloured regions
and failed to generate crossing candidates in the initial run.
Neither backend establishes verified truck unloads. Do not present either as a
trained YOLO model, a production system, or demonstrated counting accuracy.

## Run from PowerShell in the project folder
```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B src\run_counter.py --output outputs\demo_01
.\.venv\Scripts\python.exe -B src\evaluate_counts.py --predictions outputs\demo_01\events.csv --output outputs\demo_01\evaluation.json
.\.venv\Scripts\python.exe -B src\audit_dataset.py --output outputs\dataset_audit.json
```
Use a new output name for each run. Existing output paths are never overwritten.
Exit code 2 from evaluation/audit means the input is not ready, not that the
counter has passed validation. These commands do not push anything to GitHub.

Outputs: annotated.mp4, events.csv, events.sqlite, detections.csv, tracks.csv,
frames.json and run_report.json. The video calls all totals CANDIDATE counts.
The SQLite primary key makes retries of the same deterministic event idempotent.
It does not solve a physical box receiving a new track ID after occlusion.

## Counting contract
The business event remains a box leaving the truck into the receiving area.
The current implementation uses lower-center passage across the yellow segment
as an explicitly provisional proxy. It has not been calibrated against a
precise physical exit. Do not silently call these proxy crossings ground truth.

Initial tracks on the receiving side do not count as new unloads. A transition
must cross the finite gate, leave a dead band and receive multiple observations
on the destination side. Reverse movement creates a load candidate. A later
unload is a new movement. Predictions from missing frames cannot confirm events.
Large observation gaps clear crossing state. IDs are local, not inventory IDs.

The baseline tracker uses greedy motion/IoU association with size gating, not
ByteTrack. Similar overlapping cartons can swap IDs. Association quality and
the detector must be validated together. No live RTSP, queue/backpressure or
camera-reconnect deployment is claimed by this offline version.

## Configuration
config/dock.json binds geometry to the SHA256 of this clip and its 480x854 frame
size. It declares ROI, corridor polygon, active frame intervals, tracking gaps,
gate, dead band and direction. Another camera needs a reviewed configuration.
All frame coordinates and saved detections use original image coordinates.
The ONNX path uses full-frame letterboxing; the contour path uses an ROI.

## Custom nano-model adapter
An OpenCV DNN CPU adapter accepts a custom YOLO11 raw detection ONNX export:
batch 1, static square RGB input normalized by 255, nms=False, output
[1,4+number_of_classes,N], xywh in model-input pixels and class scores.
It undoes letterboxing, clips boxes, filters the trained box class and runs NMS.
Other architectures, end-to-end exports and objectness layouts need a separate
adapter. Do not rename a COCO class to box to fabricate a carton detector.

Export custom nano weights using the compatible training environment, for example:
```python
from ultralytics import YOLO
YOLO('runs/detect/cartons/weights/best.pt').export(format='onnx', imgsz=640,
                                                batch=1, dynamic=False, nms=False)
```
Review model licensing and verify export parity. Match config/model.example.json
to the real class order and training input size, then run:
```powershell
.\.venv\Scripts\python.exe -B src\run_counter.py --backend onnx --model models\cartons.onnx --metadata models\cartons.json --output outputs\onnx_01
```
No custom weights are included. Decoder unit tests do not establish that an
unprovided model runs on the target hardware. Train only after fixing the
dataset and use complete independent sessions for validation and testing.

## Ground-truth and evaluation gates
The latest reviewed baseline has seven confirmed unloads and six known misses;
see docs/REVIEW_RESULTS.md. For incomplete coverage, src/diagnose_events.py
reports recovery of confirmed positive events without assigning whole-clip
precision or recall. It does not replace the complete-coverage evaluator.

events_review.csv retains the existing context, uncertain and pending entries.
The evaluator scores only intervals explicitly marked fully_annotated in
review_intervals.csv. That status means an exhaustive human review, not merely
that one item was confirmed. Confirmed event rows must have status=confirmed,
consistent physical item identity, and exact_frame or reviewed before/after
evidence. Pending/uncertain events overlapping a completed interval block scoring.

Matching is one-to-one, same clip, box class and direction, with configurable
frame tolerance. Interval-timed ground truth permits matching over a range and
does not establish exact timing accuracy. The report separates precision,
recall and per-direction count error. No approved coverage means null accuracy
metrics. Zero false positives is not inferred from an unreviewed clip.

## What the timing report means
The report records local decode-to-rule/ledger durations and separately records
overlay/video-write durations for each frame. p50/p95/p99 include cold frames.
They are not capture-to-alert latency, do not include network/camera delay or
the history needed for confirmation, and do not prove sustained edge throughput.
Overall replay FPS includes frames where counting is disabled. Use active-frame
timings for context and benchmark long recordings on the actual target device.

## Today’s remaining milestones
### Prepare training data
`src/prepare_training.py` exports reviewed box labels into a YOLO directory.
Each entry in the source `manifest.json` needs `image`, `label`,
`training_ready` (boolean), `session_id`, and `split` (train, val or test).
Only set training_ready=true after checking every visible carton and every box
boundary. Empty label files are permitted for reviewed negative images.
Use actual independent recording sessions for session_id, not arbitrary frame
groups. All three splits are required; the exporter rejects duplicate image
content, invalid labels and sessions shared between splits. These checks cannot
detect falsely assigned session IDs or establish a sufficient dataset size.

```powershell
.\.venv\Scripts\python.exe -B src\prepare_training.py --folder data\ground_truth_v1\detection_review --output data\training_v1
```
This command is expected to block with the current unreviewed three images.
Do not change flags merely to make it pass. Once independently collected data
is reviewed, the exported data.yaml can be used for nano-model fine-tuning in
a separate training environment. Keep test sessions untouched during model
selection; evaluate counting events on complete held-out videos as well as
box-detection metrics. Training is not performed by this exporter.

### Remaining validation
1. Visually review the annotated experimental run and log failure examples.
2. Finish event ground truth, geometry agreement and complete image annotations.
3. Collect independent sessions and train/fine-tune a nano box detector.
4. Run the custom model, compare export behavior and evaluate genuine counts.
5. Profile long replay on target hardware, then implement live streaming.

Completing the software pipeline is not equivalent to achieving 75% of measured
accuracy or production readiness. The current three-frame practice dataset is
not enough to claim generalization, and its manifest still blocks training.

Technical references:
- https://docs.ultralytics.com/integrations/onnx/
- https://docs.ultralytics.com/models/yolo11/
- https://docs.opencv.org/4.x/d6/d0f/group__dnn.html
