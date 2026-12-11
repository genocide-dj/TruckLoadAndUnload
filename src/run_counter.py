"""Run an offline, single-camera carton-counting experiment."""
from pathlib import Path
import argparse,csv,hashlib,json,time,sys,platform
import cv2
import numpy as np
from truck_counter.core import Tracker,Counter,Ledger
from truck_counter.detectors import ContourDetector,OnnxDetector,TemplateDetector

ROOT=Path(__file__).resolve().parent.parent

def sha(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def validate_config(cfg,frame_shape):
    h,w=frame_shape[:2]
    if cfg['frame_size'] != [w,h]:raise ValueError('Camera dimensions do not match calibrated configuration')
    x1,y1,x2,y2=cfg['detector']['roi']
    if not (0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('Invalid ROI')
    polygon=cfg['detector']['corridor']
    if len(polygon)<3 or any(not (0<=x<w and 0<=y<h) for x,y in polygon):raise ValueError('Invalid corridor')
    gate=cfg['counter']
    if gate['a']==gate['b'] or any(not (0<=x<w and 0<=y<h) for x,y in [gate['a'],gate['b']]):raise ValueError('Invalid gate')
    if gate['confirmation']<1 or gate['deadband']<0 or gate['max_gap']<1:raise ValueError('Invalid counter thresholds')
    if cfg['tracker']['max_distance']<=0 or cfg['tracker']['max_gap']<1 or cfg['tracker']['min_hits']<1:raise ValueError('Invalid tracker thresholds')
    previous=-1
    for a,b in cfg['active_intervals']:
        if a<0 or b<a or a<=previous:raise ValueError('Active intervals must be sorted and non-overlapping')
        previous=b

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'config/dock.json')
    p.add_argument('--video',type=Path)
    p.add_argument('--output',type=Path,required=True,help='New output directory; existing directories are never overwritten')
    p.add_argument('--backend',choices=['contours','template','onnx'],default='template')
    p.add_argument('--model',type=Path);p.add_argument('--metadata',type=Path)
    p.add_argument('--template-image',type=Path,default=ROOT/'data/practice/dock_000018.jpg')
    p.add_argument('--template-label',type=Path,default=ROOT/'data/practice/dock_000018.txt')
    p.add_argument('--no-video',action='store_true')
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    video=args.video or ROOT/cfg['video']
    if not video.is_file():raise ValueError(f'Video not found: {video}')
    video_hash=sha(video)
    if cfg.get('video_sha256')!=video_hash:raise ValueError('This geometry is bound to a different clip. Create a reviewed config for the new video.')
    if args.output.exists():raise ValueError('Output directory already exists; choose a new run name')
    if args.backend=='onnx':
        if not args.model or not args.metadata:raise ValueError('--model and --metadata are required for onnx')
        detector=OnnxDetector(args.model,args.metadata)
        backend_identity=sha(args.model)+sha(args.metadata)
    elif args.backend=='template':
        detector=TemplateDetector(args.template_image,args.template_label,cfg['detector'])
        backend_identity='same_clip_template_v1'+sha(args.template_image)+sha(args.template_label)
    else:detector=ContourDetector(cfg['detector']);backend_identity='experimental_hsv_contours_v1'
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('Cannot open video')
    ok,first=cap.read()
    if not ok:cap.release();raise ValueError('Cannot decode first frame')
    try:validate_config(cfg,first.shape)
    except Exception:cap.release();raise
    fps=cap.get(cv2.CAP_PROP_FPS);reported_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps<=0:cap.release();raise ValueError('Invalid video FPS')
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    args.output.mkdir(parents=True)
    code_hash=hashlib.sha256(''.join(sha(p) for p in sorted((ROOT/'src/truck_counter').glob('*.py'))).encode()).hexdigest()
    run_key=hashlib.sha256((video_hash+json.dumps(cfg,sort_keys=True)+backend_identity+code_hash+sha(__file__)).encode()).hexdigest()[:24]
    tracker=Tracker(**cfg['tracker']);counter=Counter(**cfg['counter'])
    ledger=Ledger(args.output/'events.sqlite')
    writer=None
    if not args.no_video:
        h,w=first.shape[:2]
        writer=cv2.VideoWriter(str(args.output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():cap.release();ledger.close();raise RuntimeError('Video writer failed')
    detections_file=(args.output/'detections.csv').open('w',newline='',encoding='utf-8')
    tracks_file=(args.output/'tracks.csv').open('w',newline='',encoding='utf-8')
    dlog=csv.writer(detections_file);dlog.writerow(['frame','source_time_s','label','score','x1','y1','x2','y2'])
    tlog=csv.writer(tracks_file);tlog.writerow(['frame','track_id','label','x1','y1','x2','y2'])
    times=[];events=[];active_frames=0;frame_idx=0;previous_active=False;epochs=0
    counts={'load':0,'unload':0};wall_start=time.perf_counter()
    failure=None
    try:
        while True:
            started=time.perf_counter();ok,frame=cap.read();decoded=time.perf_counter()
            if not ok:break
            active=any(a<=frame_idx<=b for a,b in cfg['active_intervals'])
            tracks=[];detect_ms=0.;logic_ms=0.
            if active:
                if not previous_active:
                    tracker=Tracker(**cfg['tracker']);counter=Counter(**cfg['counter']);epochs+=1
                active_frames+=1
                ds=detector.detect(frame)
                polygon=np.array(cfg['detector']['corridor'],np.float32)
                ds=[d for d in ds if cv2.pointPolygonTest(polygon,d.point,False)>=0]
                detected=time.perf_counter();detect_ms=(detected-decoded)*1000
                tracks=tracker.update(ds,frame_idx)
                for d in ds:dlog.writerow([frame_idx,frame_idx/fps,d.label,d.score,*d.box])
                for t in tracks:tlog.writerow([frame_idx,t.id,t.detection.label,*t.detection.box])
                for event in counter.update(tracks,frame_idx):
                    event.update(video=video.name,source_time_s=event['frame']/fps,decision_source_time_s=frame_idx/fps,
                                 backend=args.backend,geometry_status=cfg['geometry_status'],epoch=epochs)
                    # Epoch separates identities after a disabled interval.
                    record,inserted=ledger.append(run_key+f':{epochs}',event)
                    if inserted:events.append(record);counts[event['direction']]+=1
                logic_ms=(time.perf_counter()-detected)*1000
            core_finished=time.perf_counter()
            for t in tracks:
                x1,y1,x2,y2=map(round,t.detection.box)
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,255),1)
                cv2.putText(frame,f'#{t.id}',(x1,max(15,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,0),1)
            if active:
                cv2.polylines(frame,[np.array(cfg['detector']['corridor'],np.int32)],True,(255,160,0),1)
                cv2.line(frame,tuple(cfg['counter']['a']),tuple(cfg['counter']['b']),(0,255,255),2)
            cv2.rectangle(frame,(0,0),(frame.shape[1],92),(0,0,0),-1)
            captions=[f'EXPERIMENTAL / {args.backend} / frame {frame_idx}',
                      f'Candidate unloads {counts["unload"]} / loads {counts["load"]}',
                      'UNVALIDATED GEOMETRY AND DETECTIONS' if active else 'COUNT DISABLED: unreviewed camera view']
            for j,line in enumerate(captions):cv2.putText(frame,line,(7,23+j*27),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,220,255),1)
            if writer:writer.write(frame)
            finished=time.perf_counter()
            times.append(dict(frame=frame_idx,active=active,decode_ms=(decoded-started)*1000,
                              detect_ms=detect_ms,logic_commit_ms=logic_ms,frame_to_result_ms=(core_finished-started)*1000,
                              frame_with_overlay_write_ms=(finished-started)*1000))
            previous_active=active;frame_idx+=1
        if reported_frames>0 and frame_idx!=reported_frames:failure=f'Expected {reported_frames} frames, decoded {frame_idx}; input may be truncated.'
    finally:
        cap.release();ledger.close();detections_file.close();tracks_file.close()
        if writer:writer.release()
    elapsed=time.perf_counter()-wall_start
    fields=['event_id','run_key','video','track_id','sequence','epoch','label','direction','quantity','frame','decision_frame','source_time_s','decision_source_time_s','score','status','anchor','backend','geometry_status']
    with (args.output/'events.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(events)
    (args.output/'frames.json').write_text(json.dumps(times,indent=2),encoding='utf-8')
    active_times=[r['frame_to_result_ms'] for r in times if r['active']]
    report=dict(status='incomplete' if failure else 'completed_experimental',failure=failure,backend=args.backend,
        warning='Template backend uses a reference from this same clip: demonstration only, not independent accuracy validation. Contours are not a learned detector. ONNX requires separately trained custom weights. All counts are machine candidates.',
        geometry_status=cfg['geometry_status'],video_sha256=video_hash,run_key=run_key,decoded_frames=frame_idx,
        active_frames=active_frames,count_disabled_frames=frame_idx-active_frames,source_fps=fps,
        candidate_counts=counts,wall_seconds=elapsed,offline_replay_fps_including_disabled_frames=frame_idx/max(elapsed,1e-9),
        active_frame_processing_ms={str(q):float(np.percentile(active_times,q)) for q in [50,95,99]} if active_times else {},
        latency_scope='Local decode-to-rule/ledger result, including CSV logging. Excludes camera capture/network, confirmation history, overlay and video encoding. Includes cold frames. NOT physical-event-to-alert latency.',
        python=platform.python_version(),opencv=cv2.__version__,code_sha256=code_hash,config=cfg)
    (args.output/'run_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','backend','decoded_frames','active_frames','candidate_counts','active_frame_processing_ms']},indent=2))
    return 1 if failure else 0

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as exc:print(f'ERROR: {exc}',file=sys.stderr);sys.exit(1)
