# First reviewed transfer: loading, not unloading

The user confirmed a load and approved carton bounding boxes in frames 0, 20
and 45 on 2026-12-11. The review does not establish any unload in this sequence
or an exhaustive count for dock1.mp4.

## Step 1: determine direction from the same carton

The carton labelled box 2 in frame 0 is on the inclined belt near its upper
end. By frame 20 it has moved onto the container-side rollers. The direction
is toward the container, so D1_LOAD001 has direction=load. Other sampled views
also show inward movement, but the entire video has not been exhaustively
adjudicated. Do not assume unloading from the file name or the project goal.

Box 1 at frame 0 is already inside. Its continued visibility does not create
a new transfer. The box numbers on the image are local annotation indices,
not tracker IDs or a global physical inventory.

## Step 2: annotate appearance separately

The three approved full-frame images contain 4, 5 and 5 box instances, for
14 bounding-box annotations. These are repeated observations, not 14 physical
cartons or 14 counted events. Stationary inside cartons and clipped edge
cartons are included. Labels use visible extents without guessing hidden
portions. All labels use class 0, box; movement direction is not a class.

Normalized YOLO format is `class center_x center_y width height`. Coordinates
are relative to the 854x480 image. For example, frame-0 box 2 has visible pixel
extent (359,49)-(470,134), with x2/y2 exclusive. Pixel coordinates and label
hashes are preserved in the batch's manual_review_01.json.

## Step 3: save the event without invented precision

`data/ground_truth_dock1/events_review.csv` contains D1_LOAD001, confirmed by
the user, with evidence_start_frame=0 and evidence_end_frame=20. exact_frame
is empty. This brackets the observed transfer conservatively; it does not
certify a precise physical boundary or fixed counting line. At nominal 25 FPS
the evidence spans file times 0.00-0.80 seconds. Camera movement and the abrupt
change near frame 4 prevent treating a single pixel line as calibrated truth.

## Step 4: preserve dataset readiness

Frame 20 has been added to the batch, bringing it from 14 to 15 images. Only
frames 0, 20 and 45 have status=reviewed and training_ready=true. The remaining
12 images are pending. Every frame retains session_id=dock1_source_01 and
split=unassigned. Three reviewed images do not make the whole dataset ready
for training, and neighbouring frames are not independent validation data.

The dataset audit found 14 syntactically valid boxes and blocks export because
12 images remain unreviewed. That is the intended outcome, not a failed label
conversion. Original videos and the old dock.mp4 annotations are unchanged.

## Review the saved labels

```powershell
.\.venv\Scripts\python.exe -B src\render_annotation_review.py --folder data\annotation_batches\dock1_source_01 --frames 0,20,45 --output outputs\dock1_labels_review_02
```

Saved visual evidence is in outputs/dock1_first_review. Next, annotate the
remaining selected images, trace subsequent transfers within one continuous
view, and review geometry before evaluating automatic direction/count rules.
