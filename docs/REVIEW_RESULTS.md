# Unload review results — 2026-12-11

The user confirmed seven distinct unload movements. The default template
pipeline emitted one candidate, which was visually linked to EVT003. Six
confirmed movements have no corresponding predictions. This is a failed
detection/counting baseline, not a successful factory deployment.

| Event | Conservative evidence frames | Outcome |
|---|---|---|
| EVT003 | 0-18 | Candidate at 8, decided at 9; identity confirmed |
| EVT004 | 12-24 | Missed |
| EVT005 | 20-36 | Missed |
| EVT006 | 28-44 | Missed; worker pickup still counts |
| EVT007 | 36-58 | Missed |
| EVT008 | 50-66 | Missed |
| EVT009 | 58-68 | Missed |

Each event is one physical carton movement. Exact exit timestamps remain blank.
These broad before/after intervals express uncertainty, not seven precise gate
crossing timestamps. The source FPS does not establish real factory throughput.

## What is still unknown

CTX001 was already outside at the start. CAND002 may have exited before the
clip began; it is not a confirmed within-clip unload. CAND010 is the final
upstream carton whose full exit was not established before the view change.
Frames 69-134 remain excluded. Neither uncertainty is silently treated as a
negative example. Seven is a confirmed subtotal, not a certified total.

Legacy observations with unspecified gates are retained for provenance. Only
Y002/D002 are already reconciled to EVT003. A timestamp alone cannot identify
which of several simultaneously visible cartons an old observer intended.
Do not force the remaining legacy rows into identities merely to match a total.

## Diagnostic versus full evaluation

`diagnose_events.py` matches predictions one-to-one against confirmed positive
events by time, cargo and direction. It reports unmatched confirmed events.
It deliberately leaves full-clip precision, recall and count error null.
It cannot adjudicate identity, and wide timing intervals can create misleading
matches. The sole current match has a separate human identity confirmation.

```powershell
.\.venv\Scripts\python.exe -B src\diagnose_events.py --predictions outputs\prototype_demo_01\events.csv --output outputs\confirmed_event_diagnostic_02.json
.\.venv\Scripts\python.exe -B src\build_remaining_review.py --output outputs\remaining_review_02.jpg
```

The diagnostic records input hashes. The tracked report in `reports/` is a
snapshot of the original baseline, not an automatically updated result.

## Failure analysis and next work

The same-clip appearance matcher finds partial matches, misses later cartons
and breaks track continuity. An experimental extra suppression rule removed
nested matches when intersection/smaller-box-area reached 0.9, alongside the
existing IoU threshold of 0.3. It still produced one candidate and retained
the observed identity break. It was not adopted into the project detector.

The next detector needs complete image annotations and an actual trained small
carton model. Existing three-frame labels omit visible cartons; they remain
training_ready=false. Collect independent fixed-camera recording sessions,
label all model-visible cartons consistently, and hold out entire sessions.
The current clip is development footage, not independent validation.

No model was trained, no detector performance improvement is claimed, and the
75% engineering milestone remains unverified. Current project tests: 37 passing.

## Next annotation batch

Eleven full-frame images from frames 4, 10, 18, 24, 28, 36, 44, 50, 58, 66
and 68 are prepared locally under data/annotation_batches/dock_session_01.
Each starts with an empty, explicitly unreviewed label file. These are not
negative training examples. The manifest preserves the source video hash,
frame number and session identity; split remains unassigned.

The extraction tool is reusable when new footage arrives:

```powershell
.\.venv\Scripts\python.exe -B src\prepare_annotation_batch.py --video data\raw\dock.mp4 --session-id dock_session_01 --frames 4,10,18,24,28,36,44,50,58,66,68 --output data\annotation_batches\dock_session_01_copy
```

Annotate every model-visible carton before marking an image reviewed. All
frames from this clip belong to the same session, including older practice
images. Do not assign neighbouring frames to independent train/test splits.
