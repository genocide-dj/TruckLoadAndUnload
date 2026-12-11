"""Diagnose recovery of confirmed events without claiming complete-clip accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
from truck_counter.evaluation import read_csv


def diagnose(predictions, truth, video, tolerance=3):
    if tolerance < 0:
        raise ValueError('Tolerance must be nonnegative')
    gt = [r for r in truth if r['video'] == video and r['status'] == 'confirmed']
    pred = [r for r in predictions if r['video'] == video]
    for rows in (gt, pred):
        ids = [r['event_id'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate event IDs')
    intervals = []
    for row in gt:
        exact = row.get('exact_frame', '')
        lo = int(exact) if exact != '' else int(row['evidence_start_frame'])
        hi = int(exact) if exact != '' else int(row['evidence_end_frame'])
        if not 0 <= lo <= hi:
            raise ValueError('Invalid confirmed event interval')
        intervals.append((lo, hi))
    edges = []
    for p in pred:
        frame = int(p['frame'])
        if frame < 0:
            raise ValueError('Invalid prediction frame')
        options = []
        for j, (g, (lo, hi)) in enumerate(zip(gt, intervals)):
            distance = max(lo-frame, frame-hi, 0)
            if p['label'] == g['cargo'] and p['direction'] == g['direction'] and distance <= tolerance:
                options.append((distance, j))
        edges.append([j for _, j in sorted(options)])
    assigned = {}
    def match(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or match(assigned[j], seen):
                assigned[j] = i
                return True
        return False
    for i in range(len(pred)):
        match(i, set())
    return dict(status='diagnostic_only', scope='confirmed_positive_events_not_complete_clip',
        confirmed_events=len(gt), predicted_candidates=len(pred),
        temporally_matched_confirmed_events=len(assigned),
        unmatched_confirmed_events=[g['event_id'] for j,g in enumerate(gt) if j not in assigned],
        unmatched_predictions_unadjudicated=[p['event_id'] for i,p in enumerate(pred) if i not in assigned.values()],
        matches=[dict(truth=gt[j]['event_id'],prediction=pred[i]['event_id']) for j,i in assigned.items()],
        unconfirmed_rows_excluded=sum(r['video']==video and r['status'] not in ('confirmed','already_outside_at_clip_start') for r in truth),
        tolerance_frames=tolerance, precision=None, recall=None, full_clip_count_error=None,
        warning='Timing/direction matching does not establish identity. Broad evidence intervals can match the wrong item. Unmatched predictions are not automatically false positives; confirmed positives are not exhaustive ground truth.')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--truth', type=Path, default=root/'data/ground_truth_v1/events_review.csv')
    parser.add_argument('--video', default='dock.mp4')
    parser.add_argument('--tolerance-frames', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new filename')
    result = diagnose(read_csv(args.predictions),read_csv(args.truth),args.video,args.tolerance_frames)
    result['input_sha256'] = {name:hashlib.sha256(path.read_bytes()).hexdigest()
                              for name,path in [('predictions',args.predictions),('truth',args.truth)]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
