"""Review frames without treating existing candidate logs as confirmed counts."""
from pathlib import Path
import argparse
import csv
import cv2

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,default=None)
    parser.add_argument('--start',type=int,default=0)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent.parent
    video_path=args.video or root/'data/raw/dock.mp4'
    cap=cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise SystemExit(f'Cannot open {video_path}')
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS)
    if total<=0 or fps<=0:
        cap.release();raise SystemExit('Video has no usable frame count/FPS.')
    candidates=[]
    log=root/'data/ground_truth_v1/observations_review.csv'
    if log.exists():
        with log.open(newline='',encoding='utf-8') as f:
            candidates=sorted(set(int(r['reported_frame']) for r in csv.DictReader(f)))
    idx=max(0,min(args.start,total-1));show_lines=True
    print('D/Right next; A/Left previous; N/P candidate; J jump; G lines; S snapshot; Q quit')
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Could not decode frame {idx}')
            reference_clip=video_path.resolve()==(root/'data/raw/dock.mp4').resolve()
            if show_lines and reference_clip:
                cv2.line(frame,(127,353),(171,337),(0,255,255),2)
                cv2.line(frame,(167,447),(245,401),(0,255,0),2)
            cv2.rectangle(frame,(0,0),(frame.shape[1],72),(0,0,0),-1)
            cv2.putText(frame,f'Frame {idx}/{total-1}   {idx/fps:.3f}s',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
            status='VIEW CHANGED: exit count excluded' if reference_clip and idx>=69 else 'REVIEW ONLY: candidates are not counts'
            cv2.putText(frame,status,(8,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,200,255),1)
            cv2.imshow('Ground truth review',frame)
            key=cv2.waitKeyEx(0)
            if key in (ord('q'),27):break
            if key in (ord('d'),2555904,65363):idx=min(total-1,idx+1)
            elif key in (ord('a'),2424832,65361):idx=max(0,idx-1)
            elif key==ord('n'):idx=next((n for n in candidates if n>idx),idx)
            elif key==ord('p'):idx=next((n for n in reversed(candidates) if n<idx),idx)
            elif key==ord('g'):show_lines=not show_lines
            elif key==ord('j'):
                try:idx=max(0,min(int(input('Zero-based frame number: ')),total-1))
                except ValueError:print('Enter an integer.')
            elif key==ord('s'):
                target=root/'outputs/ground_truth_review';target.mkdir(parents=True,exist_ok=True)
                path=target/f'frame_{idx:06d}.png'
                if path.exists():print(f'Preserving existing {path}')
                elif not cv2.imwrite(str(path),frame):raise RuntimeError(f'Cannot save {path}')
                else:print(f'Saved {path}')
    finally:
        cap.release();cv2.destroyAllWindows()

if __name__=='__main__':main()
