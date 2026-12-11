"""Evaluate one camera/clip only when complete review coverage is explicit."""
import csv
import math

def read_csv(path):
    with open(path,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def evaluate(predictions,truth,intervals,video,tolerance=3):
    if tolerance<0:raise ValueError('Tolerance must be non-negative')
    approved=[]
    for r in intervals:
        if r['video']==video and r['status']=='fully_annotated':
            a,b=int(r['start_frame']),int(r['end_frame'])
            if a<0 or a>b:raise ValueError('Invalid review interval')
            approved.append((a,b))
    approved.sort()
    if any(a<=prev[1] for prev,(a,b) in zip(approved,approved[1:])):raise ValueError('Overlapping review intervals')
    def inside(f):return any(a<=f<=b for a,b in approved)
    if not approved:
        return dict(status='not_ready',reason='No fully_annotated interval. Pending review must not be treated as zero ground-truth events.',precision=None,recall=None,count_error=None)
    ids=[r['event_id'] for r in truth if r['video']==video]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate ground-truth event IDs')
    gt=[];unresolved=[]
    for r in truth:
        if r['video']!=video:continue
        exact=r.get('exact_frame','')
        lo=int(exact) if exact!='' else int(r['evidence_start_frame'])
        hi=int(exact) if exact!='' else int(r['evidence_end_frame'])
        if lo>hi:raise ValueError('Inverted event interval')
        overlap=any(lo<=b and hi>=a for a,b in approved)
        if not overlap:continue
        if r['status']=='already_outside_at_clip_start':continue
        if r['status']!='confirmed':unresolved.append(r['event_id']);continue
        if not any(a<=lo<=hi<=b for a,b in approved):
            return dict(status='not_ready',reason='Confirmed event timing straddles incomplete coverage.',precision=None,recall=None,count_error=None)
        gt.append(dict(row=r,lo=lo,hi=hi))
    if unresolved:return dict(status='not_ready',reason='Resolve pending/uncertain events in approved coverage.',unresolved=unresolved,precision=None,recall=None,count_error=None)
    pred=[p for p in predictions if p['video']==video and inside(int(p['frame']))]
    pids=[p['event_id'] for p in pred]
    if len(pids)!=len(set(pids)):raise ValueError('Duplicate predicted event IDs')
    edges=[]
    for p in pred:
        frame=int(p['frame']);options=[]
        for j,g in enumerate(gt):
            r=g['row']
            if p['label']!=r['cargo'] or p['direction']!=r['direction']:continue
            distance=max(g['lo']-frame,frame-g['hi'],0)
            if distance<=tolerance:options.append((distance,j))
        edges.append([j for _,j in sorted(options)])
    assigned={}
    def match(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or match(assigned[j],seen):assigned[j]=i;return True
        return False
    for i in range(len(pred)):match(i,set())
    tp=len(assigned);fp=len(pred)-tp;fn=len(gt)-tp
    breakdown={}
    for direction in ('unload','load'):
        pcount=sum(p['direction']==direction for p in pred);gcount=sum(g['row']['direction']==direction for g in gt)
        breakdown[direction]=dict(predicted=pcount,ground_truth=gcount,signed_error=pcount-gcount,absolute_error=abs(pcount-gcount))
    return dict(status='evaluated',scope='one_clip_one_camera',approved_intervals=approved,tolerance_frames=tolerance,
        true_positive=tp,false_positive=fp,false_negative=fn,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/(tp+fn) if tp+fn else None,count_error=len(pred)-len(gt),by_direction=breakdown,
        interval_timed_ground_truth=sum(g['lo']!=g['hi'] for g in gt),
        matches=[dict(prediction=pred[i]['event_id'],truth=gt[j]['row']['event_id']) for j,i in assigned.items()],
        warning='Interval-timed events allow a range of matching frames. These metrics do not establish exact timing accuracy.')
