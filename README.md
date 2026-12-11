# TruckLoadAndUnload

Experimental one-camera box-unloading prototype for factory CCTV.

The offline pipeline connects detection, tracking, directional counting,
SQLite event storage and evaluation. The default detector is same-clip
template matching, not a trained carton model. Counts are machine candidates.

See [setup and commands](PROTOTYPE_GUIDE.md),
[review of the first unload candidate](docs/CANDIDATE_01_REVIEW.md), and
[prototype acceptance checklist](docs/PROTOTYPE_MILESTONES.md).

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B src\run_counter.py --output outputs\demo_01
```

The clip and practice images are local inputs, not distributed by this repo.
Use the original `data/raw/dock.mp4` and frame-18 practice image/label specified
in the guide. Configuration is bound to the clip hash. A new camera needs its
own reviewed geometry. No trained model weights are included.

The longer local `dock1.mp4` has also been inspected and 14 review frames
prepared. See [new-video intake](docs/DOCK1_INTAKE.md). It needs its own
annotations and geometry before counting; the old configuration does not apply.
The [first transfer review](docs/DOCK1_FIRST_TRANSFER.md) identifies a **load**
into the container and approves 14 box labels across three images. Direction
must be established from movement, not assumed from the unloading project name.

Ground truth currently contains seven user-confirmed unloads with uncertain
timing. The template baseline matches one and misses six of these confirmed
movements. Full-clip accuracy remains unscored because boundary cases and
exhaustive coverage are unresolved. See [review results](docs/REVIEW_RESULTS.md).
