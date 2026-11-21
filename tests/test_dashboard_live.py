"""Dashboard API and mode integration without training or changing saved results."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.live.service import DashboardLiveService
from app.recorded.server import create_app
from app.recorded.data import load_review

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'live-demo'))
from engine import LiveSession

def fixture():
    spec=importlib.util.spec_from_file_location('dashboard_sampler',ROOT/'live-demo/assets/combined/sampling.py')
    sampler=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampler)
    return SimpleNamespace(config=json.loads((ROOT/'app/shooting/practice_camera_a.json').read_text()),
        sampler=sampler,manifest={'seconds_after':1.25},score=lambda *args:('made',32),
        classifiers={name:SimpleNamespace(predict=lambda raw:[dict(predicted='made',made_score=.8)]) for name in ('cnn','gru')},
        detector=SimpleNamespace(predict=lambda image:[]))

class DashboardLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.review=load_review()

    def setUp(self):
        self.models=fixture();self.loads=[]
        def load():self.loads.append(1);return self.models,LiveSession
        self.service=DashboardLiveService('cpu',loader=load)
        self.api=create_app(deepcopy(self.review),live_service=self.service)
        self.client=TestClient(self.api)
        self.jpeg=cv2.imencode('.jpg',np.zeros((32,32,3),np.uint8))[1].tobytes()

    def start_request(self, **kwargs):
        # Model the current browser contract; raw self.client.post is retained
        # in compatibility tests to exercise missing/mismatched settings.
        if 'content' not in kwargs:
            options={'room_recovery':False,**kwargs.pop('json',{})}
            kwargs['json']=options
            mode='on' if options['room_recovery'] is True else 'off'
        else:mode='off'
        kwargs['headers']={'X-Room-Recovery':mode,**kwargs.get('headers',{})}
        return self.client.post('/api/live/start',**kwargs)

    def start(self,model='gru'):
        response=self.start_request(headers={'X-Model':model})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['token']

    def frame(self,token,time=0,body=None):
        return self.client.post('/api/live/frame',headers={'X-Session':token,'X-Time':str(time)},content=body or self.jpeg)

    def stop(self,token):return self.client.post('/api/live/stop',headers={'X-Session':token})

    def test_recorded_view_never_loads_models_or_changes_results(self):
        before=self.client.get('/api/review').json()
        self.assertEqual(self.loads,[])
        self.assertIn('Live camera',self.client.get('/').text)
        token=self.start('cnn');self.frame(token);self.stop(token)
        self.assertEqual(before,self.client.get('/api/review').json())
        self.assertEqual(before['summary']['court_locations_available'],39)
        self.assertEqual(self.loads,[1])

    def test_model_choice_stop_restart_and_stale_tokens(self):
        token=self.start('cnn');self.assertEqual(self.frame(token).json()['model'],'cnn')
        final=self.stop(token).json()
        self.assertTrue(final['closed']);self.assertEqual(final['pending'],0)
        self.assertEqual(final,self.stop(token).json())
        self.assertEqual(self.frame(token,1).status_code,409)
        new=self.start('gru');self.assertNotEqual(token,new)
        self.assertEqual(self.frame(new).json()['model'],'gru')
        self.assertEqual(self.stop(token).status_code,409)
        self.assertEqual(self.loads,[1])

    def test_empty_stop_and_short_ending_unknown(self):
        token=self.start();self.assertEqual(self.stop(token).json()['events'],[])
        token=self.start('cnn');self.frame(token)
        r=self.service.session.recovery;r.last_tick=30
        r.primary.pending.append((0,100,(100,100,140,140)))
        r.primary.history.extend((t,120,50+2*t) for t in range(31))
        final=self.stop(token).json()
        self.assertEqual(final['counts'],dict(made=0,missed=0,unknown=1))
        self.assertEqual(final['events'][0]['reason'],'incomplete_recording_end')

    def test_invalid_model_origin_frames_and_routes(self):
        self.assertEqual(self.start_request(headers={'X-Model':'bad'}).status_code,400)
        self.assertEqual(self.loads,[])
        self.assertEqual(self.start_request(headers={'Origin':'https://unrelated.example'}).status_code,403)
        token=self.start()
        self.assertEqual(self.frame(token,body=b'invalid').status_code,400)
        self.assertEqual(self.frame(token,time='nan').status_code,400)
        self.assertEqual(self.client.post('/api/live/nope').status_code,404)
        self.assertEqual(self.client.post('/api/live/frame',content=b'x'*3_000_001).status_code,413)
        self.assertEqual(self.client.get('/live-assets/engine.py').status_code,404)

    def test_live_assets_and_sample_range(self):
        for name in ['camera.js','session.js']:
            self.assertEqual(self.client.get('/live-assets/'+name).status_code,200)
        response=self.client.get('/api/live/sample.mp4',headers={'Range':'bytes=0-31'})
        self.assertEqual(response.status_code,206);self.assertEqual(len(response.content),32)

    def test_stop_serialises_after_inflight_frame(self):
        entered=threading.Event();release=threading.Event()
        def predict(image):entered.set();release.wait(5);return []
        self.models.detector.predict=predict
        token=self.start()
        with ThreadPoolExecutor(2) as executor:
            pending=executor.submit(self.frame,token)
            self.assertTrue(entered.wait(3));done=executor.submit(self.stop,token)
            self.assertFalse(done.done());release.set()
            self.assertFalse(pending.result().json()['closed'])
            self.assertTrue(done.result().json()['closed'])

    def test_portable_missing_recorded_assets_keeps_live_routes(self):
        with patch('app.recorded.server.load_review',side_effect=FileNotFoundError):
            client=TestClient(create_app(live_service=self.service))
        self.assertEqual(client.get('/').status_code,200)
        self.assertEqual(client.get('/api/review').status_code,503)
        self.assertEqual(client.post('/api/live/start',headers={'X-Model':'cnn','X-Room-Recovery':'off'},json={'room_recovery':False}).status_code,200)

    def test_model_load_failure_is_explicit_and_recorded_view_works(self):
        def fail():raise RuntimeError('missing fixture weights')
        self.service.loader=fail
        response=self.start_request()
        self.assertEqual(response.status_code,503);self.assertIn('could not load',response.json()['error'])
        self.assertEqual(self.client.get('/api/review').status_code,200)

if __name__=='__main__':unittest.main()
