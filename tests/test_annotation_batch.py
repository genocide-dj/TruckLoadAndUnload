from pathlib import Path
import json
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from prepare_annotation_batch import prepare

class AnnotationBatchTests(unittest.TestCase):
    def make_video(self,root):
        path=root/'sample.avi'
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,64))
        if not writer.isOpened():
            self.skipTest('MJPG test writer unavailable')
        for level in (20,100,200):
            writer.write(np.full((64,64,3),level,np.uint8))
        writer.release()
        return path
    def test_extracted_frames_cannot_silently_become_negatives(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);video=self.make_video(root);out=root/'batch'
            prepare(video,[0,2],'session1',out)
            rows=json.loads((out/'manifest.json').read_text())
            self.assertEqual([r['frame'] for r in rows],[0,2])
            self.assertTrue(all(r['training_ready'] is False and r['split']=='unassigned' for r in rows))
            self.assertEqual(len({r['source_video_sha256'] for r in rows}),1)
            self.assertTrue(all((out/r['label']).read_text()=='' for r in rows))
    def test_out_of_bounds_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);video=self.make_video(root);out=root/'batch'
            with self.assertRaisesRegex(ValueError,'beyond'):
                prepare(video,[99],'session1',out)
            self.assertFalse(out.exists())
    def test_duplicate_frames_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'unique'):
                prepare(Path(d)/'missing.avi',[1,1],'session1',Path(d)/'out')
