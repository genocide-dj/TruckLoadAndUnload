"""Export reviewed annotations with session-separated train/val/test splits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from audit_dataset import audit


def prepare(folder, output):
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise ValueError('Output already exists; choose a new directory')
    report = audit(folder)
    if report['status'] == 'blocked' or not report['images']:
        raise ValueError('Annotation audit blocked export: ' + '; '.join(report['issues'] or ['empty dataset']))
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    sessions, splits, pixels, source_splits = {}, set(), set(), {}
    import cv2
    for item in manifest:
        split, session = item.get('split'), item.get('session_id', '').strip()
        if split not in ('train', 'val', 'test') or not session:
            raise ValueError('Each image needs split=train/val/test and a real session_id')
        if item.get('training_ready') is not True:
            raise ValueError('training_ready must be the boolean true after human review')
        if session in sessions and sessions[session] != split:
            raise ValueError('Session leakage: ' + session)
        sessions[session] = split
        source_hash = item.get('source_video_sha256')
        if source_hash:
            if source_hash in source_splits and source_splits[source_hash] != split:
                raise ValueError('Source-video leakage: frames from one video cross dataset splits')
            source_splits[source_hash] = split
        splits.add(split)
        im = cv2.imread(str(folder / item['image']))
        digest = hashlib.sha256(str(im.shape).encode() + im.tobytes()).hexdigest()
        if digest in pixels:
            raise ValueError('Duplicate decoded image: ' + item['image'])
        pixels.add(digest)
    if splits != {'train', 'val', 'test'}:
        raise ValueError('Provide independent train, val and held-out test sessions')
    # All validation finishes before writing any output.
    output.mkdir(parents=True)
    for i, item in enumerate(manifest):
        import cv2
        name = f'{i:06d}'
        image_dir = output / 'images' / item['split']
        label_dir = output / 'labels' / item['split']
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        # Lossless re-encoding keeps image content independent of source suffix.
        if not cv2.imwrite(str(image_dir / (name + '.png')), cv2.imread(str(folder / item['image']))):
            raise OSError('Could not write exported image')
        shutil.copyfile(folder / item['label'], label_dir / (name + '.txt'))
    yaml = ('path: ' + json.dumps(output.resolve().as_posix()) + '\n'
            'train: images/train\nval: images/val\ntest: images/test\n'
            'names:\n  0: box\n')
    (output / 'data.yaml').write_text(yaml, encoding='utf-8')
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return {'images': len(manifest), 'sessions': sessions, 'data_yaml': str(output / 'data.yaml'),
            'warning': 'Structural checks do not prove annotation correctness or sufficient data diversity.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.folder, args.output), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Training export blocked: {exc}\n')
