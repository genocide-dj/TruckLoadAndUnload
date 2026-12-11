# Candidate 01: one supported unload, uncertain timing

Reviewed on 2026-12-11. The user confirmed this is the same smaller carton
followed from the truck onto the receiving rollers. Ground truth EVT003 is
now confirmed. This is an individual event review, not a complete clip score.

## 1. Follow identity before judging the timestamp

The carton is upstream at frame 0 and approaches the entrance at frame 4.
Machine track 6 encloses this carton at frames 4, 8 and 12. The same carton
is visibly downstream by frame 18 and continues toward the lower rollers.
It is distinct from the large carton already outside at clip start and the
early-pickup carton handled near the entrance.

## 2. Explain the machine decision

The machine measures the detected box's lower-center point against the yellow
segment. Negative distance is the upstream side for this configuration.

| Frame | Signed distance (pixels) | Rule interpretation |
|---|---:|---|
| 4 | -12.99 | Upstream observation |
| 6 | +2.05 | Inside the 3-pixel dead band |
| 7 | 0.00 | Inside the dead band |
| 8 | +8.97 | First qualifying downstream observation |
| 9 | +11.19 | Second downstream observation; emit candidate |
| 12 | +29.65 | Continues downstream |

The candidate timestamp is frame 8 (0.267 s in this file). The decision is
made at frame 9 (0.300 s). This introduces one source-frame interval of
confirmation delay for this crossing, in addition to processing time. It
is not a measurement of physical-event-to-alert latency.

## 3. Record the correct conclusion

Candidate `1c839919c273676d879553b6` is supported as the unload movement
recorded by EVT003. Its timestamp lies inside the conservative 0-18 evidence
interval, but exact physical departure remains unresolved. A lower-center
point crossing a drawn line is not proof that the trailing carton extent
has cleared the physical truck boundary.

Keep exact_frame empty. Do not tighten the evidence interval to fit the
prediction. Do not move the gate simply to make this one example pass.

The yellow-line observation Y002 at frame 10 and downstream observation
D002 at frame 26 belong to this same confirmed event. Count the movement once.

## 4. Record failures separately

Track 6 is absent at frames 14 and 18 although the carton remains visible.
This is a tracking continuity failure; the correct early candidate does not
validate the tracker. The same-clip template detector also produces multiple
partial matches on cartons. A learned, independently evaluated small detector
is still required. No thresholds were tuned against this reviewed candidate.

## 5. Preserve evaluation boundaries

CTX001 remains already_outside_at_clip_start. CAND002 remains uncertain.
Other observations still need identity reconciliation. Frames 0-68 are not
fully annotated; frames 69-134 remain excluded after the view change. Therefore
whole-clip precision, recall and count error remain unavailable.

## Reproduce the visual evidence

From the project root, after running the demo:

```powershell
.\.venv\Scripts\python.exe -B src\build_candidate_review.py --run outputs\prototype_demo_01 --output outputs\candidate_review_01
```

Each evidence image shows raw pixels on the left and the logged track, anchor
and reference gate on the right. Upscaling aids inspection and adds no detail.
The visual tool currently uses this clip's fixed review crop.
