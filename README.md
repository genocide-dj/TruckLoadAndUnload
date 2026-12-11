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

Ground truth currently contains one user-confirmed unload with uncertain
timing. Full-clip accuracy remains unscored until exhaustive review is complete.
