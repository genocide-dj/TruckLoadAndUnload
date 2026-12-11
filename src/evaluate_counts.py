from pathlib import Path
import argparse,json,sys
from truck_counter.evaluation import evaluate,read_csv
ROOT=Path(__file__).resolve().parent.parent

def main():
    p=argparse.ArgumentParser(description='Evaluate event counts only on explicitly completed ground-truth intervals.')
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--truth',type=Path,default=ROOT/'data/ground_truth_v1/events_review.csv')
    p.add_argument('--intervals',type=Path,default=ROOT/'data/ground_truth_v1/review_intervals.csv')
    p.add_argument('--video',default='dock.mp4');p.add_argument('--tolerance-frames',type=int,default=3)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Evaluation output already exists; choose a new path')
    report=evaluate(read_csv(args.predictions),read_csv(args.truth),read_csv(args.intervals),args.video,args.tolerance_frames)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
    return 0 if report['status']=='evaluated' else 2

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,KeyError,FileNotFoundError) as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
