from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from diagnose_events import diagnose

def gt(eid, frame, status='confirmed'):
    return dict(event_id=eid,video='x',status=status,exact_frame=str(frame),cargo='box',direction='unload')
def pred(eid,frame):
    return dict(event_id=eid,video='x',frame=str(frame),label='box',direction='unload')

class DiagnosticTests(unittest.TestCase):
    def test_only_confirmed_positives_and_no_full_metrics(self):
        r=diagnose([pred('p',10)],[gt('a',10),gt('b',30),gt('c',40,'uncertain')],'x')
        self.assertEqual(r['confirmed_events'],2)
        self.assertEqual(r['unmatched_confirmed_events'],['b'])
        self.assertIsNone(r['precision']);self.assertIsNone(r['recall'])
    def test_duplicates_cannot_recover_twice(self):
        r=diagnose([pred('p',10),pred('q',10)],[gt('a',10)],'x')
        self.assertEqual(r['temporally_matched_confirmed_events'],1)
        self.assertEqual(len(r['unmatched_predictions_unadjudicated']),1)
    def test_maximum_cardinality_assignment(self):
        r=diagnose([pred('p',12),pred('q',9)],[gt('a',10),gt('b',14)],'x',2)
        self.assertEqual(r['temporally_matched_confirmed_events'],2)
    def test_wrong_direction_not_recovered(self):
        p=pred('p',10);p['direction']='load'
        self.assertEqual(diagnose([p],[gt('a',10)],'x')['unmatched_confirmed_events'],['a'])
    def test_interval_timing_supported(self):
        g=gt('a',10);g.update(exact_frame='',evidence_start_frame='8',evidence_end_frame='12')
        self.assertEqual(diagnose([pred('p',10)],[g],'x',0)['temporally_matched_confirmed_events'],1)
