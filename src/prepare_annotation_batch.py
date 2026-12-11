"""Extract explicit review frames; blank labels remain UNREVIEWED, not negatives."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2


def prepare(video, frames, session_id, output):
    video, output = Path(video), Path(output)
    if output.exists():
        raise ValueError('Output exists; choose a new directory')
    if not session_id.strip() or not frames or len(set(frames)) != len(frames) or min(frames) < 0:
        raise ValueError('Provide a session ID and unique nonnegative frame numbers')
    digest = hashlib.sha256()
    with video.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    cap = cv2.VideoCapture(str(video))
    decoded = []
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video')
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count and max(frames) >= count:
            raise ValueError('Requested frame lies beyond the video')
        for frame in sorted(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {frame}')
            decoded.append((frame,image))
    finally:
        cap.release()
    # Decode first so invalid requests do not create a partial annotation batch.
    (output/'images').mkdir(parents=True)
    (output/'labels').mkdir()
    manifest=[]
    for frame,image in decoded:
        name=f'frame_{frame:06d}'
        image_path=output/'images'/f'{name}.png'
        if not cv2.imwrite(str(image_path),image):
            raise OSError('Could not write review image')
        (output/'labels'/f'{name}.txt').write_text('')
        manifest.append(dict(image=f'images/{name}.png',label=f'labels/{name}.txt',
            frame=frame,source_video=video.name,source_video_sha256=digest.hexdigest(),
            sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
            session_id=session_id,split='unassigned',status='needs_review',training_ready=False,
            reason='Blank label is unreviewed. Label every model-visible carton; do not treat as a negative.'))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(images=len(manifest),session_id=session_id,training_ready=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--session-id',required=True)
    parser.add_argument('--frames',required=True,help='Comma-separated zero-based frame numbers')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        frames=[int(x) for x in args.frames.split(',')]
        print(json.dumps(prepare(args.video,frames,args.session_id,args.output),indent=2))
    except (ValueError,OSError) as exc:
        parser.exit(2,f'Annotation extraction blocked: {exc}\n')
