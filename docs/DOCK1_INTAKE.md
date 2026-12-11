# dock1.mp4 intake

All 506 frames decoded successfully. The video is 854x480 at nominal 25 FPS,
with a nominal duration of 20.24 seconds. Its source SHA256 is recorded in
reports/dock1_intake.json and in the annotation manifest.

The footage shows plain cartons on a conveyor at a shipping container. This
is visibly different from dock.mp4. Source provenance and independent-session
status are not verified. It is edited demonstration footage with camera motion,
not a verified fixed CCTV recording.

## Review boundaries

Visual inspection around the two largest non-black transitions confirmed
major viewpoint changes at frames 182 (7.28 s) and 322 (12.88 s). Frame 505 is
black. Frames 4 and 78 also have abrupt image changes; their cause and temporal
continuity are unresolved. The three broad views are review groups, not certified
continuous static-camera segments. Additional edits or drift can require finer
division. Raw pixel-difference peaks are only cues for manual inspection.

No counting geometry has been approved for this file. Do not replace the hash
in config/dock.json and reuse its coordinates. Each usable view needs reviewed
geometry, direction and identity resets. Any camera drift must be handled or
the affected interval excluded. Events spanning a cut cannot be inferred from
the cut alone.

## Annotation preparation

Fourteen full-frame review images have been saved locally in:

`data/annotation_batches/dock1_source_01/images/`

Frames: 0, 45, 91, 137, 181, 183, 229, 275, 321, 323, 367, 413, 459, 500.
The manifest records video hash, frame number, image hash, one shared source
group, split=unassigned and training_ready=false. Empty label files represent
unfinished annotation, not confirmed negative images. The black frame is not
included. Label every visible in-scope carton, including stationary cartons,
before approving an image for training.

Do not use the three views as three independent sessions. The exporter now
also rejects one source-video hash appearing in multiple splits even if its
session names differ. Visually different source videos still require source
and session review before claiming independent validation.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -B src\inspect_recording.py --video data\raw\dock1.mp4 --output outputs\dock1_intake_02
.\.venv\Scripts\python.exe -B src\prepare_annotation_batch.py --video data\raw\dock1.mp4 --session-id dock1_source_01 --frames 0,45,91,137,181,183,229,275,321,323,367,413,459,500 --output data\annotation_batches\dock1_source_01_copy
```

At intake the event file was header-only. Subsequent review confirmed one
LOAD, D1_LOAD001, and approved 14 box labels across frames 0, 20 and 45.
Frame 20 was added, bringing the batch to 15 images. See DOCK1_FIRST_TRANSFER.md.
Review intervals remain pending; no unload total or full-clip accuracy has
been established. The seven confirmed unloads and six known misses in the
previous report refer only to dock.mp4.

Next: review direction and the first complete carton transfer in view A,
annotate carton boxes in the selected frames, and calibrate the usable view
without assuming a downstream conveyor crossing is the physical truck exit.
