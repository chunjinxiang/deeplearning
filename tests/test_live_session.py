"""Live lifecycle regression: fake scoring isolates event and HTTP semantics."""
import importlib.util
import json
from pathlib import Path
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'live-demo'))
from engine import LiveSession
from run import make_server

HOOP = (100, 100, 140, 140)

def models():
    spec = importlib.util.spec_from_file_location('live_test_sampler', ROOT/'live-demo/assets/combined/sampling.py')
    sampler = importlib.util.module_from_spec(spec); spec.loader.exec_module(sampler)
    return SimpleNamespace(config=json.loads((ROOT/'app/shooting/practice_camera_a.json').read_text()),
        sampler=sampler, manifest={'seconds_after':1.25}, score=lambda *args: ('made',32),
        detector=SimpleNamespace(predict=lambda frame: []))

def event(event_id, source='primary', start=0, predicted='made'):
    return dict(event_id=event_id,source=source,start_tick=start,end_tick=start+100,
        anchor_tick=start+30,hoop=HOOP,positions=[[t,120,90+t] for t in range(start,start+20)],
        terminal=False,ending_complete=True,predictions={'gru':dict(predicted=predicted,
        reason='neural_model',observed=32)})

class LiveLifecycleTests(unittest.TestCase):
    def setUp(self): self.session=LiveSession(models(),1280)

    def test_later_primary_replaces_secondary_without_double_count(self):
        r=self.session.recovery
        r._accept(event(1,'secondary',predicted='missed'))
        first=self.session.snapshot()
        r._accept(event(2,'primary'))
        second=self.session.snapshot()
        self.assertEqual(first['counts'],dict(made=0,missed=1,unknown=0))
        self.assertEqual(second['counts'],dict(made=1,missed=0,unknown=0))
        self.assertEqual([e['id'] for e in second['events']],[2])
        self.assertGreater(second['revision'],first['revision'])

    def test_duplicate_never_increments_total(self):
        r=self.session.recovery
        r._accept(event(1));r._accept(event(2))
        self.assertEqual(sum(self.session.snapshot()['counts'].values()),1)
        self.assertEqual(len(r.suppressed),1)

    def test_separate_shots_remain_separate(self):
        r=self.session.recovery
        r._accept(event(1));r._accept(event(2,start=180))
        self.assertEqual(sum(self.session.snapshot()['counts'].values()),2)

    def pending(self,last):
        r=self.session.recovery;r.last_tick=last
        r.primary.pending.append((0,100,HOOP))
        r.primary.history.extend((t,120,50+2*t) for t in range(last+1))

    def test_stop_with_short_ending_is_unknown_without_padding(self):
        self.pending(30)
        result=self.session.finish()
        self.assertEqual(result['counts'],dict(made=0,missed=0,unknown=1))
        self.assertEqual(result['events'][0]['reason'],'incomplete_recording_end')
        self.assertEqual(result['pending'],0)
        self.assertEqual(self.session.recovery.events[0]['end_tick'],30)
        self.assertTrue(all(p[0]<=30 for p in self.session.recovery.events[0]['positions']))

    def test_stop_with_enough_ending_can_resolve(self):
        self.pending(70)
        result=self.session.finish()
        self.assertEqual(result['counts']['made'],1)
        self.assertTrue(result['events'][0]['terminal'])

    def test_finish_twice_has_identical_snapshot_and_revision(self):
        self.pending(70)
        self.assertEqual(self.session.finish(),self.session.finish())

    def test_finish_releases_delayed_secondary_once(self):
        r=self.session.recovery
        r.rescue_buffer.append(event(1,'secondary'))
        self.assertEqual(self.session.finish()['counts']['made'],1)
        self.assertEqual(self.session.finish()['pending'],0)

    def test_empty_recording_and_rejected_late_frame(self):
        result=self.session.finish()
        self.assertEqual(result['events'],[])
        self.assertTrue(result['closed'])
        with self.assertRaises(ValueError):self.session.update_detections([],1)

    def test_selected_architecture_is_used_for_pending_ending(self):
        fake=models()
        calls=[]
        def score(xy,start,end,hoop,model_name):
            calls.append((model_name,xy.copy()))
            return ('made' if model_name=='gru' else 'missed'),32
        fake.score=score
        outcomes=[]
        for model_name in ['gru','cnn']:
            self.session=LiveSession(fake,1280,model_name)
            self.pending(70)
            outcomes.append(self.session.finish()['events'][0]['predicted'])
        self.assertEqual(outcomes,['made','missed'])
        np.testing.assert_array_equal(calls[0][1],calls[1][1])

    def test_model_choice_is_validated_and_read_only(self):
        with self.assertRaises(ValueError):LiveSession(models(),1280,'random')
        with self.assertRaises(AttributeError):self.session.model_name='cnn'

    def test_duplicate_timestamp_and_backwards_time(self):
        one=self.session.update_detections([],1)
        self.assertEqual(one,self.session.update_detections([],1))
        with self.assertRaises(ValueError):self.session.update_detections([],0.5)

class LiveHTTPTests(unittest.TestCase):
    def setUp(self):
        self.models=models()
        self.server=make_server(self.models,0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}'
        self.jpeg=cv2.imencode('.jpg',np.zeros((32,32,3),np.uint8))[1].tobytes()

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()

    def post(self,path,token=None,body=b'',time=0,model=None):
        headers={'Origin':self.url,'X-Time':str(time)}
        if token:headers['X-Session']=token
        if model is not None:headers['X-Model']=model
        with urlopen(Request(self.url+path,data=body,headers=headers),timeout=10) as response:
            return json.load(response)

    def test_empty_stop_idempotence_restart_and_old_token(self):
        token=self.post('/start')['token']
        final=self.post('/stop',token)
        self.assertTrue(final['closed']);self.assertEqual(final['pending'],0)
        self.assertEqual(final,self.post('/stop',token))
        with self.assertRaises(HTTPError) as ctx:self.post('/frame',token,self.jpeg)
        self.assertEqual(ctx.exception.code,409)
        new=self.post('/start')['token'];self.assertNotEqual(token,new)
        with self.assertRaises(HTTPError):self.post('/stop',token)
        self.assertFalse(self.post('/frame',new,self.jpeg)['closed'])
        self.assertEqual(self.post('/stop',new)['events'],[])

    def test_stop_waits_for_inflight_inference(self):
        entered=threading.Event();release=threading.Event()
        def detect(frame):entered.set();release.wait(5);return []
        self.models.detector.predict=detect
        token=self.post('/start')['token']
        with ThreadPoolExecutor(2) as executor:
            frame=executor.submit(self.post,'/frame',token,self.jpeg)
            self.assertTrue(entered.wait(3))
            stopped=executor.submit(self.post,'/stop',token)
            self.assertFalse(stopped.done())
            release.set()
            self.assertFalse(frame.result()['closed'])
            self.assertTrue(stopped.result()['closed'])

    def test_cnn_session_keeps_selected_model_through_stop_and_restart(self):
        token=self.post('/start',model='cnn')['token']
        view=self.post('/frame',token,self.jpeg,model='gru')
        self.assertEqual(view['model'],'cnn')  # frame headers cannot change session architecture
        stopped=self.post('/stop',token)
        self.assertEqual(stopped['model_label'],'Trajectory 1D CNN')
        self.assertEqual(stopped,self.post('/stop',token))
        other=self.post('/start',model='gru')['token']
        self.assertEqual(self.post('/frame',other,self.jpeg)['model'],'gru')

    def test_invalid_model_does_not_destroy_active_session(self):
        token=self.post('/start',model='cnn')['token']
        with self.assertRaises(HTTPError) as ctx:self.post('/start',model='unknown')
        self.assertEqual(ctx.exception.code,400)
        self.assertEqual(self.post('/frame',token,self.jpeg)['model'],'cnn')

    def test_static_session_script_is_served(self):
        with urlopen(self.url+'/session.js') as response:
            self.assertIn(b'createSessionTransport',response.read())

if __name__=='__main__':unittest.main()
