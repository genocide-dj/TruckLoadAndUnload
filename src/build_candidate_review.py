"""Build a reproducible visual evidence sheet for one emitted candidate."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np


def build(video, run, config, output, event_id=None):
    report = json.loads((run / 'run_report.json').read_text())
    cfg = json.loads(config.read_text())
    digest = hashlib.sha256()
    with video.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != report['video_sha256']:
        raise ValueError('Video does not match the recorded run')
    if cfg != report['config']:
        raise ValueError('Configuration differs from the recorded run')
    if cfg['frame_size'] != [480, 854]:
        raise ValueError('This review crop supports only the dock clip dimensions')
    with (run / 'events.csv').open(newline='') as stream:
        events = list(csv.DictReader(stream))
    selected = [e for e in events if event_id is None or e['event_id'] == event_id]
    if len(selected) != 1:
        raise ValueError('Select exactly one candidate using --event-id')
    event = selected[0]
    if event['run_key'] != report['run_key'] + ':' + event['epoch']:
        raise ValueError('Candidate does not belong to this run')
    with (run / 'tracks.csv').open(newline='') as stream:
        tracks = {int(t['frame']): t for t in csv.DictReader(stream)
                  if t['track_id'] == event['track_id']}
    gate = cfg['counter']
    center = int(event['frame'])
    indices = sorted(set(max(0, center + delta) for delta in (-4, -2, -1, 0, 1, 2, 4, 6, 10)))
    if output.exists():
        raise ValueError('Output already exists')
    cap = cv2.VideoCapture(str(video))
    tiles, rows, decoded_indices = [], [], []
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        for frame in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                continue
            decoded_indices.append(frame)
            raw = image.copy()
            a, b = tuple(gate['a']), tuple(gate['b'])
            cv2.line(image, a, b, (0, 255, 255), 1)
            t = tracks.get(frame)
            row = {'frame': frame, 'observed_track': t is not None}
            if t:
                x1, y1, x2, y2 = (int(float(t[k])) for k in ('x1', 'y1', 'x2', 'y2'))
                point = ((x1 + x2) / 2, y2)
                length = np.hypot(b[0]-a[0], b[1]-a[1])
                signed = ((b[0]-a[0])*(point[1]-a[1]) - (b[1]-a[1])*(point[0]-a[0])) / length
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 1)
                cv2.circle(image, (round(point[0]), round(point[1])), 2, (0, 0, 255), -1)
                row.update(lower_center=list(point), signed_distance_px=float(signed))
            rows.append(row)
            # Fixed crop for this clip, with an unmarked pane for visual comparison.
            left = cv2.resize(raw[280:460, 100:275], (350, 360), interpolation=cv2.INTER_NEAREST)
            right = cv2.resize(image[280:460, 100:275], (350, 360), interpolation=cv2.INTER_NEAREST)
            title = np.full((56, 700, 3), 255, np.uint8)
            cv2.putText(title, f'Frame {frame} | {frame/fps:.3f}s | raw / track {event["track_id"]} + gate',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (20,20,20), 1)
            detail = f'Signed anchor distance: {row["signed_distance_px"]:.2f} px' if t else 'Track not observed'
            cv2.putText(title, detail, (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .5, (20,20,20), 1)
            tiles.append(np.vstack((title, np.hstack((left, right)))))
    finally:
        cap.release()
    if not tiles:
        raise ValueError('No frames decoded')
    output.mkdir(parents=True)
    for idx, tile in enumerate(tiles):
        if not cv2.imwrite(str(output / f'frame_{decoded_indices[idx]:06d}.jpg'), tile):
            raise OSError('Cannot write evidence image')
    (output / 'trace.json').write_text(json.dumps({'event':event, 'trace':rows}, indent=2))
    return rows


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=root / 'data/raw/dock.mp4')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--config', type=Path, default=root / 'config/dock.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--event-id')
    args = p.parse_args()
    print(json.dumps(build(args.video,args.run,args.config,args.output,args.event_id),indent=2))
