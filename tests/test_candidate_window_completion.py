"""Real sampler, synthetic tracks: isolate bounded waiting and genuine EOF behaviour."""
import importlib.util,json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from courtvision.live_recovery import RecoverySession

ROOT=Path(__file__).resolve().parents[1]
HOOP=(100,100,140,140)

class CandidateWindowTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('window_test_sampler',ROOT/'live-demo/assets/combined/sampling.py')
        sampler=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampler)
        self.calls=[]
        def score(xy,a,b,h):
            self.calls.append((a,b,xy.copy()))
            return {'predictions':{'gru':{'predicted':'made','reason':'neural_model','observed':32}}}
        self.r=RecoverySession(json.loads((ROOT/'app/shooting/practice_camera_a.json').read_text()),1280,score,sampler)

    def prepare(self,last=62,requested=62):
        r=self.r;r.last_tick=last;r.primary.pending.append((0,requested,HOOP))
        r.primary.history.extend((t,120,50+2*t) for t in range(last+1))
        return r

    def test_one_missing_frame_stays_pending_then_uses_real_frame(self):
        r=self.prepare();r._drain(r.primary)
        self.assertEqual(len(r.primary.pending),1);self.assertEqual(self.calls,[]);self.assertEqual(r.events,[])
        r.last_tick=63;r.primary.history.append((63,120,176));r._drain(r.primary)
        e=r.events[0];self.assertTrue(e['ending_complete']);self.assertEqual(e['end_tick'],63)
        self.assertEqual(e['requested_end_tick'],62);self.assertEqual(e['emitted_tick'],63)
        self.assertEqual(len(self.calls),1);self.assertEqual(e['predictions']['gru']['predicted'],'made')

    def test_real_cutoff_before_required_frame_stays_unknown(self):
        r=self.prepare();r._drain(r.primary);r.finish();e=r.events[0]
        self.assertEqual(e['end_tick'],62);self.assertFalse(e['ending_complete'])
        self.assertEqual(e['predictions']['gru']['reason'],'incomplete_recording_end')
        self.assertEqual(e['predictions']['gru']['predicted'],'unknown')
        self.assertTrue(all(p[0]<=62 for p in e['positions']))
        self.assertEqual(len(self.calls[0][2]),63)

    def test_complete_original_window_is_not_extended(self):
        r=self.prepare(last=100,requested=70);r._drain(r.primary);e=r.events[0]
        self.assertEqual(e['end_tick'],70);self.assertEqual(self.calls[0][1],70)
        self.assertTrue(e['ending_complete']);self.assertEqual(len(self.calls[0][2]),71)

    def test_stop_after_completion_is_idempotent(self):
        r=self.prepare(last=63);r._drain(r.primary);before=json.dumps(r.events)
        r.finish();r.finish();self.assertEqual(json.dumps(r.events),before)
        self.assertEqual(len(self.calls),1);self.assertFalse(r.primary.pending)

    def test_no_track_times_out_without_fabricating_coordinates(self):
        r=self.r;r.primary.pending.append((0,62,HOOP));r.last_tick=99;r._drain(r.primary)
        self.assertEqual(len(r.primary.pending),1)
        r.last_tick=100;r._drain(r.primary);e=r.events[0]
        self.assertEqual(e['end_tick'],100);self.assertEqual(e['positions'],[])
        self.assertEqual(e['predictions']['gru']['predicted'],'unknown')
        self.assertEqual(e['predictions']['gru']['reason'],'insufficient_ending_context')
        self.assertFalse(e['terminal'])

    def test_anchor_that_moves_forward_cannot_extend_indefinitely(self):
        r=self.prepare(last=100)
        r.sampler=SimpleNamespace(sample_basket_window=lambda xy,a,b,h,*args:(np.arange(32),b,'moving'))
        r._drain(r.primary);e=r.events[0]
        self.assertEqual(e['end_tick'],100);self.assertFalse(e['ending_complete'])
        self.assertFalse(r.primary.pending);self.assertEqual(e['predictions']['gru']['predicted'],'unknown')

    def test_pending_candidate_does_not_block_independent_ready_candidate(self):
        r=self.prepare();r.primary.pending.append((0,62,(100,0,140,40)))
        r._drain(r.primary)
        self.assertEqual(len(r.primary.pending),1);self.assertEqual(len(r.events),1)
        self.assertEqual(r.events[0]['anchor_tick'],0);self.assertTrue(r.events[0]['ending_complete'])

    def test_sparse_source_time_does_not_fill_missing_measurements(self):
        r=self.prepare();r.primary.history=type(r.primary.history)(p for p in r.primary.history if p[0]%2==0)
        r.last_tick=64;r.primary.history.append((64,120,178));r._drain(r.primary)
        self.assertEqual(len(r.events),1)
        xy=self.calls[0][2];self.assertTrue(np.isnan(xy[1::2]).all())
        self.assertTrue(all(p[0]%2==0 for p in r.events[0]['positions']))

if __name__=='__main__':unittest.main()
