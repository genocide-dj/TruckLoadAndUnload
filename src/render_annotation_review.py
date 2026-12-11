"""Render saved YOLO labels on selected review images without changing labels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def render(folder, frames, output):
    if output.exists():raise ValueError('Output exists; choose a new directory')
    manifest=json.loads((folder/'manifest.json').read_text())
    selected=[r for r in manifest if r['frame'] in frames]
    if {r['frame'] for r in selected}!=set(frames):raise ValueError('Requested frame missing from manifest')
    rendered=[]
    for row in selected:
        image=cv2.imread(str(folder/row['image']))
        if image is None:raise ValueError('Cannot read '+row['image'])
        h,w=image.shape[:2]
        for i,line in enumerate((folder/row['label']).read_text().splitlines(),1):
            cls,x,y,bw,bh=map(float,line.split())
            if not np.isfinite([cls,x,y,bw,bh]).all() or cls!=0 or min(bw,bh)<=0:
                raise ValueError('Invalid box label')
            x1,y1,x2,y2=x-bw/2,y-bh/2,x+bw/2,y+bh/2
            if min(x1,y1)<-1e-6 or max(x2,y2)>1+1e-6:raise ValueError('Box outside image')
            a=(max(0,round(x1*w)),max(0,round(y1*h)))
            b=(min(w-1,round(x2*w)-1),min(h-1,round(y2*h)-1))
            cv2.rectangle(image,a,b,(0,255,0),1)
            cv2.putText(image,f'box {i}',(a[0],max(15,a[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
        # Add a band rather than covering source pixels.
        band=np.full((40,w,3),255,np.uint8)
        cv2.putText(band,f'Frame {row["frame"]} | {row["status"]} | numbers are image-local',
                    (8,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
        rendered.append((row['frame'],np.vstack((band,image))))
    output.mkdir(parents=True)
    for frame,image in rendered:
        if not cv2.imwrite(str(output/f'labels_{frame:06d}.jpg'),image):raise OSError('Cannot write review image')
    return len(rendered)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--frames',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:print(f'Rendered {render(args.folder,[int(x) for x in args.frames.split(",")],args.output)} images')
    except (ValueError,OSError) as exc:parser.exit(2,f'Render blocked: {exc}\n')
