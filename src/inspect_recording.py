"""Decode a recording and save an intake report plus uniformly sampled views."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np


def inspect(video, output):
    if output.exists():
        raise ValueError('Output exists; choose a new directory')
    digest=hashlib.sha256()
    with video.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release();raise ValueError('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps<=0 or reported<=0:
        cap.release();raise ValueError('No usable FPS/frame metadata')
    selected=set(np.linspace(0,reported-1,min(12,reported)).astype(int).tolist())
    tiles=[];differences=[];last=None;count=0;width=height=0
    output.mkdir(parents=True)
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            height,width=image.shape[:2]
            gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(96,96)).astype(np.float32)
            if last is not None:
                differences.append(dict(frame=count,mean_absolute_change=float(np.abs(gray-last).mean())))
            last=gray
            if count in selected:
                if not cv2.imwrite(str(output/f'frame_{count:06d}.jpg'),image):
                    raise OSError('Cannot write sample')
                scale=min(320/width,240/height)
                thumb=cv2.resize(image,(round(width*scale),round(height*scale)))
                tile=np.full((278,320,3),240,np.uint8)
                tile[38:38+thumb.shape[0],:thumb.shape[1]]=thumb
                cv2.putText(tile,f'{count} / {count/fps:.2f}s',(6,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
                tiles.append(tile)
            count+=1
    finally:
        cap.release()
    if not tiles:raise ValueError('No frames decoded')
    while len(tiles)%4:tiles.append(np.full_like(tiles[0],240))
    if not cv2.imwrite(str(output/'contact_sheet.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])):
        raise OSError('Cannot write contact sheet')
    result=dict(video=video.name,sha256=digest.hexdigest(),width=width,height=height,fps=fps,
        reported_frames=reported,decoded_frames=count,duration_s=count/fps,
        status='decoded' if count==reported else 'incomplete',
        sample_frames=sorted(n for n in selected if n<count),
        largest_frame_changes=sorted(differences,key=lambda r:r['mean_absolute_change'],reverse=True)[:12],
        warning='Large image differences are review cues, not certified shot cuts. Duration uses nominal FPS. No event count, independent-session status or calibration is inferred.')
    (output/'intake.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:print(json.dumps(inspect(args.video,args.output),indent=2))
    except (ValueError,OSError) as exc:parser.exit(2,f'Intake failed: {exc}\n')
