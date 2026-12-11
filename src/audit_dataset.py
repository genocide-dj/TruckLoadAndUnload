"""Audit existing review labels without certifying them for training."""
from pathlib import Path
import argparse,json,hashlib,sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parent.parent

def audit(folder):
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    issues=[];hashes={};boxes=0
    for item in manifest:
        image=folder/item['image'];label=folder/item['label']
        if not image.is_file() or not label.is_file():issues.append(f'Missing pair: {image.name}');continue
        digest=hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes:issues.append(f'Duplicate image: {image.name} / {hashes[digest]}')
        hashes[digest]=image.name
        if cv2.imread(str(image)) is None:issues.append(f'Unreadable image: {image.name}')
        for n,row in enumerate(label.read_text().splitlines(),1):
            try:
                cls,x,y,w,h=map(float,row.split());boxes+=1
                if not np.isfinite([cls,x,y,w,h]).all() or cls!=0 or w<=0 or h<=0 or min(x-w/2,y-h/2)<0 or max(x+w/2,y+h/2)>1:raise ValueError()
            except ValueError:issues.append(f'Invalid YOLO row: {label.name}:{n}')
        if not item.get('training_ready',False):issues.append(f'Human annotation review pending: {image.name}')
    return dict(status='blocked' if issues else 'structurally_valid',images=len(manifest),boxes=boxes,issues=issues,
                warning='Range checks cannot verify missing objects or semantic label correctness. Separate loading sessions are needed for train/validation/test.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=ROOT/'data/ground_truth_v1/detection_review');p.add_argument('--output',type=Path)
    args=p.parse_args();report=audit(args.folder)
    if args.output:
        if args.output.exists():raise SystemExit('Output already exists')
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));sys.exit(2 if report['status']=='blocked' else 0)
