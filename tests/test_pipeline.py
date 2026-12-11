from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from truck_counter.core import Detection,Track,Tracker,Counter,Ledger
from truck_counter.detectors import decode_yolo11,letterbox
from truck_counter.evaluation import evaluate
from run_counter import validate_config

def track(x,y,tid=1):return Track(tid,Detection((x-2,y-5,x+2,y),.9),0)
def counter():return Counter((0,10),(100,10),deadband=1,confirmation=2,max_gap=3)
def feed(c,ys,x=50):
    result=[]
    for frame,y in enumerate(ys):result+=c.update([track(x,y)],frame)
    return result
def truth(eid='g1',frame=10,direction='unload',status='confirmed'):
    return dict(event_id=eid,video='test.mp4',cargo='box',direction=direction,status=status,exact_frame=str(frame),evidence_start_frame=str(frame),evidence_end_frame=str(frame))
def pred(eid='p1',frame=10,direction='unload'):
    return dict(event_id=eid,video='test.mp4',label='box',direction=direction,frame=str(frame))
COVERAGE=[dict(video='test.mp4',start_frame='0',end_frame='99',status='fully_annotated')]

class CountingTests(unittest.TestCase):
    def test_reviewed_candidate_trace_timestamps(self):
        c=Counter((127,353),(171,337),deadband=3,confirmation=2,max_gap=3)
        samples=[(4,144,333),(5,147,339),(6,149.5,347),(7,149,345),(8,150.5,354),(9,151.5,356),(10,159,355),(12,156,374)]
        events=[]
        for f,x,y in samples:
            found=c.update([track(x,y,6)],f)
            if f<9:self.assertEqual(found,[])
            events.extend(found)
        self.assertEqual(len(events),1)
        self.assertEqual((events[0]['frame'],events[0]['decision_frame'],events[0]['direction']),(8,9,'unload'))
    def test_one_crossing_and_pause(self):
        events=feed(counter(),[5,6,10,13,14,14,14]);self.assertEqual(len(events),1);self.assertEqual(events[0]['direction'],'unload')
    def test_initial_outside_not_counted(self):self.assertEqual(feed(counter(),[14,15,16,18]),[])
    def test_deadband_jitter_not_counted(self):self.assertEqual(feed(counter(),[5,10,11,10,9,10,5]),[])
    def test_reversal_reload(self):
        events=feed(counter(),[5,5,14,14,5,5,14,14]);self.assertEqual([e['direction'] for e in events],['unload','load','unload'])
    def test_single_side_excursion_rejected(self):self.assertEqual(feed(counter(),[5,14,5,5]),[])
    def test_crossing_outside_gate_segment(self):self.assertEqual(feed(counter(),[5,5,14,14],x=120),[])
    def test_large_gap_does_not_invent_crossing(self):
        c=counter();c.update([track(50,5)],0);self.assertEqual(c.update([track(50,14)],10),[]);self.assertEqual(c.update([track(50,15)],11),[])
    def test_predicted_track_not_evidence(self):
        c=counter();c.update([track(50,5)],0);t=track(50,14);t.observed=False
        self.assertEqual(c.update([t],1),[]);self.assertEqual(c.update([t],2),[])
    def test_track_ids_never_reused(self):
        t=Tracker(max_gap=1,min_hits=1);a=t.update([Detection((0,0,10,10),.9)],0)[0].id
        t.update([],1);b=t.update([Detection((0,0,10,10),.9)],3)[0].id;self.assertNotEqual(a,b)
    def test_association_is_one_to_one(self):
        t=Tracker(min_hits=1);t.update([Detection((0,0,10,10),.9)],0)
        tracks=t.update([Detection((1,0,11,10),.9),Detection((2,0,12,10),.8)],1)
        self.assertEqual(len({x.id for x in tracks}),2)
    def test_ledger_retry_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/'db.sqlite');e=dict(track_id=1,sequence=1,direction='unload')
            a,inserted=l.append('run',e);b,repeated=l.append('run',e)
            self.assertTrue(inserted);self.assertFalse(repeated);self.assertEqual(a,b);l.close()

class EvaluationTests(unittest.TestCase):
    def test_unreviewed_is_not_zero_events(self):
        self.assertEqual(evaluate([],[],[],'test.mp4')['status'],'not_ready')
    def test_pending_truth_blocks_score(self):
        self.assertEqual(evaluate([pred()],[truth(status='pending_human_review')],COVERAGE,'test.mp4')['status'],'not_ready')
    def test_duplicate_prediction_is_false_positive(self):
        r=evaluate([pred(),pred('p2')],[truth()],COVERAGE,'test.mp4');self.assertEqual((r['true_positive'],r['false_positive']),(1,1))
    def test_wrong_direction_not_match(self):
        r=evaluate([pred(direction='load')],[truth()],COVERAGE,'test.mp4');self.assertEqual((r['false_positive'],r['false_negative']),(1,1))
    def test_maximum_matching(self):
        r=evaluate([pred('p1',12),pred('p2',9)],[truth('g1',10),truth('g2',14)],COVERAGE,'test.mp4',2);self.assertEqual(r['true_positive'],2)
    def test_interval_match(self):
        g=truth();g.update(exact_frame='',evidence_start_frame='8',evidence_end_frame='12')
        r=evaluate([pred()],[g],COVERAGE,'test.mp4',0);self.assertEqual(r['true_positive'],1);self.assertEqual(r['interval_timed_ground_truth'],1)
    def test_ignored_camera_interval(self):
        intervals=[dict(video='test.mp4',start_frame=0,end_frame=20,status='fully_annotated')]
        r=evaluate([pred(frame=80)],[],intervals,'test.mp4');self.assertEqual(r['false_positive'],0);self.assertIsNone(r['recall'])
    def test_duplicate_ground_truth_rejected(self):
        with self.assertRaises(ValueError):evaluate([],[truth(),truth()],COVERAGE,'test.mp4')
    def test_empty_reviewed_scene(self):
        r=evaluate([pred()],[],COVERAGE,'test.mp4');self.assertEqual(r['false_positive'],1);self.assertEqual(r['precision'],0)

class ModelTests(unittest.TestCase):
    def test_letterbox_inverse(self):
        im=np.zeros((720,1280,3),np.uint8);_,s,px,py=letterbox(im,640)
        raw=np.array([[[320],[320],[100],[100],[.9]]],np.float32)
        d=decode_yolo11(raw,['box'],s,px,py,im.shape)[0]
        np.testing.assert_allclose(d.box,(540,260,740,460))
    def test_wrong_export_shape_rejected(self):
        with self.assertRaises(ValueError):decode_yolo11(np.zeros((1,300,6)),['box'],1,0,0,(640,640,3))
    def test_invalid_box_rejected(self):
        raw=np.array([[[320],[320],[-100],[100],[.9]]],np.float32)
        self.assertEqual(decode_yolo11(raw,['box'],1,0,0,(640,640,3)),[])

if __name__=='__main__':unittest.main()
