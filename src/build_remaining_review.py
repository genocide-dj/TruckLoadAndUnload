from pathlib import Path
import cv2
import numpy as np
import argparse
import hashlib
import json
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Reproduce the manually pointed six-carton review sheet; arrows are not detection boxes.')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
out=args.output
if out.exists():parser.error('Output exists; choose a new filename')
video=root/'data/raw/dock.mp4'
expected=json.loads((root/'config/dock.json').read_text())['video_sha256']
if hashlib.sha256(video.read_bytes()).hexdigest()!=expected:parser.error('Review points belong to a different video')
cap=cv2.VideoCapture(str(video))
items=[('EVT004',[(12,(138,326)),(18,(150,355)),(24,(161,390))]),
       ('EVT005',[(20,(142,331)),(28,(142,360)),(36,(146,402))]),
       ('EVT006',[(28,(130,347)),(36,(139,366)),(44,(173,392))]),
       ('EVT007',[(36,(129,332)),(48,(123,358)),(58,(134,414))]),
       ('EVT008',[(50,(111,340)),(58,(129,382)),(66,(151,425))]),
       ('EVT009',[(58,(119,352)),(62,(125,375)),(68,(131,384))])]
rows=[]
for name,spec in items:
    tiles=[]
    for frame,point in spec:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok
        cv2.arrowedLine(im,(250,310),point,(255,255,0),1,tipLength=.1)
        crop=cv2.resize(im[275:480,100:280],(360,410),interpolation=cv2.INTER_NEAREST)
        title=np.full((34,360,3),255,np.uint8)
        cv2.putText(title,f'{name} | frame {frame}',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
        tiles.append(np.vstack((title,crop)))
    rows.append(np.hstack(tiles))
cap.release()
out.parent.mkdir(parents=True,exist_ok=True)
if not cv2.imwrite(str(out),np.vstack(rows)):raise OSError('Could not save review sheet')
