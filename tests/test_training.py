import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare_training import prepare


class TrainingExportTests(unittest.TestCase):
    def fixture(self, root):
        rows = []
        for i, split in enumerate(('train', 'val', 'test')):
            cv2.imwrite(str(root / f'{i}.png'), np.full((20, 20, 3), i * 50, np.uint8))
            (root / f'{i}.txt').write_text('0 0.5 0.5 0.4 0.4\n')
            rows.append(dict(image=f'{i}.png', label=f'{i}.txt', training_ready=True,
                             session_id=f'session{i}', split=split))
        return rows

    def run_case(self, change=None, error=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = self.fixture(root)
            if change:
                change(rows)
            (root / 'manifest.json').write_text(json.dumps(rows))
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    prepare(root, root / 'export')
                self.assertFalse((root / 'export').exists())
            else:
                result = prepare(root, root / 'export')
                self.assertEqual(result['images'], 3)
                self.assertTrue((root / 'export/data.yaml').exists())
                self.assertEqual(len(list((root / 'export/images').rglob('*.png'))), 3)

    def test_reviewed_separate_sessions_export(self):
        self.run_case()

    def test_pending_review_blocks_all_writes(self):
        self.run_case(lambda r: r[0].update(training_ready=False), 'review pending')

    def test_session_leakage_blocks_all_writes(self):
        self.run_case(lambda r: r[1].update(session_id='session0'), 'Session leakage')

    def test_source_video_cannot_cross_splits_under_different_session_names(self):
        def same_source(rows):
            rows[0]['source_video_sha256']='a'*64
            rows[1]['source_video_sha256']='a'*64
        self.run_case(same_source, 'Source-video leakage')

    def test_missing_test_split_blocks_all_writes(self):
        self.run_case(lambda r: r[2].update(split='train'), 'held-out test')

    def test_string_review_flag_rejected(self):
        self.run_case(lambda r: r[0].update(training_ready='false'), 'boolean true')
