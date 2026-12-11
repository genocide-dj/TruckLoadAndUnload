# Ground truth v1: truck unloading

## Step 1: agreed business event
An unload is one physical box leaving the truck into the receiving area.
The user confirmed this definition. A worker picking up the box before the
green line does not cancel the unload. Passing the green line later does not
create a second unload. A pause does not create another event.

Count movements, not globally unique inventory: a box returned to the truck
creates a separate load event; subsequently unloading it creates another
unload event. Do not combine pallets, sacks and boxes into one unit total.
This clip's initial ground-truth exercise covers boxes only.

## Step 2: separate the two annotation tasks
Event annotation answers WHEN a transfer occurred and WHICH physical box
made it. Detection annotation answers WHERE every target box is in one image.
An image bounding box is not itself a counted event.

## Step 3: scope the evidence
Frames are zero-based (0 through 134). Nominal frame rate is 30 FPS; time in
this video file is frame/30 seconds. The clip may be edited or sped up: do not
interpret this as measured real-world processing or conveyor speed.
The old yellow endpoints (127,353) and (171,337) are a reference near the
truck/roller entrance. They are not a calibrated 3-D truck boundary. The green
line (167,447) to (245,401) is a downstream reference only.

The view changes sharply between frames 68 and 69. Use 0-68 for the first
review exercise. Frames 69-134 do not provide a usable truck-exit view under
the old geometry, so mark them excluded_camera_view_changed, not zero events.
Even within 0-68, use visible physical doorway/roller evidence and allow
uncertainty if occlusion or camera drift makes a crossing ambiguous.

## Step 4: annotate a physical box through time
Give the same box a manual item ID across the truck exit, pickup and green
line. Do not assume rows in different old CSVs represent different boxes.
Find a frame where the box is still on the truck side, then one where it is
clearly outside. Use first_frame_clearly_outside as the timing convention.
The visible rear/trailing extent clearing the doorway is stronger evidence
than an arbitrary bounding-box corner touching the drawn yellow line.

If exact departure is hidden but the same box is visible before and after,
record the last certainly-inside and first certainly-outside frames as an
uncertainty interval. Leave exact_frame blank. If identity or transfer cannot
be established, use status=uncertain and exclude it from exact-event scoring.
An item already outside at frame 0 is status=already_outside_at_clip_start,
not a new unload within the observed interval. If only post-exit evidence is
visible, use status=uncertain instead of inventing an earlier crossing.

Confirmed means a human has reconciled the physical item and the evidence.
Candidate rows from the old logs are NOT confirmed ground truth. The number
of candidate rows is NOT the unload total. Do not score excluded intervals as
negative examples. Later predictions and ground truth must use the same
included intervals and declared timing-tolerance policy.

## Step 5: fix duplicate detection examples
detection_review contains one image per unique source frame: 4, 10 and 18.
For frames 4 and 10, the multi-box annotations replace the single-box variant
as the REVIEW starting point, not as certified training labels. Original
practice files remain untouched. The manifest records source files and hashes.

All three examples remain needs_review / training_ready=false. The existing
full-frame images contain many additional cartons in the stacks and carried
by workers. A generic class named box requires consistent labeling of all
in-scope visible boxes. Simply keeping the multi labels does not solve this.

For a small initial model, choose and document a fixed crop/mask around the
transfer corridor, use the same preprocessing in training and inference, and
label all recognizable boxes in the model-visible region, including stationary
ones. Let the event rule decide which moving boxes count. Do not use 'moving'
as an appearance-only class while identical static cartons remain unlabeled.

Use tight visible-extent boxes for this pilot. For partial occlusion, include
the visible parts belonging to the same instance without guessing a fully
hidden shape. If the instance cannot be identified reliably, flag the image
for review. Frame 18 needs an additional upstream-carton check. Frames 4 and
10 need review of carried/partly hidden cartons and the scope of background.
No dataset.yaml or train/validation split is supplied because these examples
are not training-ready and all come from the same short clip.

## Step 6: review tools and handoff
Run from the project root:
  .venv\Scripts\python.exe src\review_ground_truth.py
Keys: D/Right next, A/Left previous, N next candidate, P previous candidate,
G toggle reference lines, J jump to frame (terminal prompt), S save a review
snapshot, Q quit. Frame 69 onward displays an exclusion warning.
This viewer does not create confirmed events automatically.

Review events into events_review.csv, keeping evidence_start_frame,
evidence_end_frame and an item ID. Each confirmed unload is one row.
For frame 4, first identify the box already on the lower rollers at frame 0:
its later green-line passage must not become a new truck-exit event.

Existing source annotations and logs have been preserved. This package fixes
duplicate organization and makes uncertainty explicit; event reconciliation
and bounding-box completeness still require step-by-step review.
