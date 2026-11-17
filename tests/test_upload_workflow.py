"""Upload integration contracts; generated pixels and injected models are not accuracy evidence."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import av
import numpy as np
from fastapi.testclient import TestClient
from app.recorded.server import create_app
from app.uploads.jobs import Jobs
from courtvision.uploads.storage import Store, read, write, sha
from courtvision.uploads.media import frames, prepare
from courtvision.uploads.pipeline import TrainingGrid, run_analysis
from courtvision.uploads.settings import validate
from courtvision.uploads.profiles import assessment_allowed, enrol, load_compatible


def video(path, times=(0, .017, .033, .1, .133, .2), origin=2, rotation=0):
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        stream.codec_context.time_base = stream.time_base = Fraction(1, 1000000)
        stream.options = {'bf':'0'}
        if rotation:stream.set_display_rotation(rotation)
        for i, seconds in enumerate(times):
            image = np.zeros((48,64,3), np.uint8)
            image[:, i:i+8] = (80,160,240)
            f = av.VideoFrame.from_ndarray(image, format='bgr24')
            f.pts, f.time_base = round((origin+seconds)*1000000), Fraction(1,1000000)
            for packet in stream.encode(f):out.mux(packet)
        for packet in stream.encode():out.mux(packet)


def settings(model='gru'):
    return dict(model=model, pose_enabled=False, court_enabled=False, setup_frame=0,
                basket=[30,4,45,14], shooting=[0,0,64,48])


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)

    def source(self):
        folder = self.store.create('uploads', state='received', name='phone.mov', source_file='original.mov')
        video(folder/'original.mov')
        media = prepare(folder/'original.mov', folder)
        self.store.status(folder,'ready',source_sha256=sha(folder/'original.mov'),media=media)
        return folder, media

    def test_vfr_original_pts_playback_and_frame_identity(self):
        folder, media = self.source()
        rows = list(frames(folder/'original.mov'))
        self.assertEqual([r['index'] for r in rows],list(range(6)))
        np.testing.assert_allclose([r['seconds'] for r in rows],[0,.017,.033,.1,.133,.2],atol=1e-6)
        self.assertNotEqual(rows[0]['origin'],'0')
        self.assertTrue(media['variable_frame_rate'])
        np.testing.assert_allclose([r['seconds'] for r in frames(folder/'playback.mp4')],[r['seconds'] for r in rows],atol=.0001)
        self.assertEqual(media['frame_count'],6)

    def test_training_grid_uses_nearest_real_frame_without_duplicating_gaps(self):
        observed=[]
        grid=TrainingGrid(lambda detections,seconds:observed.append((detections,seconds)))
        for t in [0,.017,.033,.1,.133,.2]:grid.add(t,t)
        grid.flush()
        self.assertEqual([x[0] for x in observed],[0,.033,.1,.133,.2])
        self.assertNotIn(2/30,[x[1] for x in observed])

    def test_phone_rotation_uses_same_upright_pixels_for_preview_and_inference(self):
        folder = self.store.create('uploads', state='received')
        video(folder/'original.mov',rotation=90)
        rows=list(frames(folder/'original.mov'))
        self.assertEqual(rows[0]['image'].shape,(64,48,3))
        info=prepare(folder/'original.mov',folder)
        self.assertEqual((info['width'],info['height']),(48,64))
        self.assertEqual(list(frames(folder/'playback.mp4'))[0]['image'].shape,(64,48,3))

    def test_second_server_cannot_recover_or_cancel_an_owned_store(self):
        jobs=Jobs(self.store)
        self.addCleanup(jobs.shutdown)
        with self.assertRaisesRegex(ValueError,'Another dashboard'):
            Jobs(self.store)

    def test_real_preparation_worker_completes_while_manager_is_alive(self):
        folder=self.store.create('uploads',state='received',name='phone.mov',source_file='original.mov')
        video(folder/'original.mov')
        jobs=Jobs(self.store)
        self.addCleanup(jobs.shutdown)
        jobs.submit('uploads',folder.name)
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            status=read(folder/'manifest.json')
            if status['state'] not in {'queued','preparing'}:break
            time.sleep(.05)
        self.assertEqual(status['state'],'ready',status)
        self.assertEqual(status['media']['frame_count'],6)

    def test_absent_parent_prevents_orphan_worker_publication(self):
        folder=self.store.create('uploads',state='received',name='phone.mov',source_file='original.mov')
        video(folder/'original.mov')
        worker=subprocess.Popen([sys.executable,'-m','courtvision.uploads.worker',str(self.store.root),'uploads',folder.name,'--parent-pid',str(2**30)],
                                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        self.assertEqual(worker.wait(timeout=10),3)
        self.assertNotEqual(read(folder/'manifest.json')['state'],'ready')

    def test_settings_require_real_regions_identity_and_calibration(self):
        media=dict(frame_count=10,width=64,height=48)
        self.assertFalse(validate(settings(),media)['court_enabled'])
        for change in [dict(model='other'),dict(setup_frame=True),dict(basket=[0,0,100,100]),
                       dict(pose_enabled=True),dict(court_enabled=True),dict(pose_enabled='yes')]:
            with self.subTest(change=change),self.assertRaises(ValueError):validate(dict(settings(),**change),media)

    def test_both_model_routes_observe_every_original_frame_and_keep_eof_unknown(self):
        source,media=self.source()
        for model,terminal in [('cnn',False),('cnn',True),('gru',False),('gru',True)]:
            seen, ticks = [], []
            detector=SimpleNamespace(predict=lambda im:(seen.append(im.shape) or []))
            raw=dict(event_id=9,emitted_tick=6,positions=[])
            class Session:
                def __init__(self,models,width,model_name):
                    self.recovery=SimpleNamespace(events=[raw]);self.model_name=model_name
                def update_detections(self,detections,seconds):ticks.append(seconds)
                def finish(self):
                    return dict(events=[dict(id=9,start_seconds=0,end_seconds=.2,predicted='made',reason='neural_model',ending_complete=False,terminal=terminal)])
            run=self.store.create('runs',state='queued',upload_id=source.name,settings=settings(model),device='cpu')
            result=run_analysis(self.store,run,lambda **kw:None,lambda:None,
                                loader=lambda:(SimpleNamespace(detector=detector),Session))
            self.assertEqual(len(seen),6)
            self.assertEqual(set(seen),{(48,64,3)})
            self.assertEqual(len(ticks),5)
            shot=result['records'][0]
            self.assertEqual(shot['shooting']['outcome'],'unknown')
            self.assertEqual(shot['shooting']['reason'],'incomplete_recording_end' if terminal else 'insufficient_ending_context')
            self.assertIsNone(shot['court']['xy'])
            self.assertIsNone(shot['pose']['consistency_score'])
            self.assertIn(model.upper(),result['model_label'])
            self.assertEqual(shot['shot_id'],run.name+'_00009')
            self.assertTrue((run/'evidence.sqlite').is_file())

    def test_api_reopen_range_requests_and_result_integrity_without_inference(self):
        source,media=self.source()
        run=self.store.create('runs',state='completed',upload_id=source.name,settings=settings(),device='cpu')
        result=dict(records=[],run_id=run.name)
        write(run/'results.json',result)
        write(run/'checksums.json',{'results.json':sha(run/'results.json')})
        self.store.status(run,'completed',checksums_sha256=sha(run/'checksums.json'))
        app=create_app(review={'records':[]},upload_store=self.store)
        with TestClient(app) as client:
            reopened=client.get(f'/api/upload-runs/{run.name}/results')
            self.assertEqual(reopened.status_code,200)
            self.assertEqual(reopened.json()['records'],[])
            response=client.get(f'/api/uploads/{source.name}/media',headers={'Range':'bytes=0-15'})
            self.assertEqual(response.status_code,206)
            self.assertEqual(len(response.content),16)
            self.assertEqual(client.get('/api/upload-runs/invalid').status_code,400)
            self.assertEqual(client.post('/api/uploads',headers={'Origin':'https://elsewhere','X-Filename':'x.mp4'},content=b'x').status_code,403)
            self.assertEqual(client.post('/api/upload-runs',json=[]).status_code,400)
            write(run/'results.json',{'records':[{'forged':True}]})
            self.assertEqual(client.get(f'/api/upload-runs/{run.name}/results').status_code,409)

    def test_enrolment_minimum_overlap_and_assessment_holdout(self):
        with self.assertRaises(ValueError):enrol(self.store,'0'*32,['a']*10,True)
        with self.assertRaises(ValueError):enrol(self.store,'0'*32,list(map(str,range(9))),True)
        profile=dict(provenance=dict(source_sha256='source',last_reference_release=20))
        self.assertFalse(assessment_allowed(profile,'source',20))
        self.assertFalse(assessment_allowed(profile,'source',21))
        self.assertTrue(assessment_allowed(profile,'source',22))
        self.assertTrue(assessment_allowed(profile,'different-original',1))

    def test_ten_reviewed_references_save_without_training_and_require_compatible_setup(self):
        run=self.store.create('runs',state='completed')
        ids=[f'shot_{i}' for i in range(10)]
        windows={key:np.random.default_rng(i).random((48,17,3)) for i,key in enumerate(ids)}
        np.savez_compressed(run/'reference_candidates.npz',**windows)
        result=dict(source_sha256='source',settings=dict(player='Pat',camera_setup='Tripod A',hand='right'),
                    records=[dict(shot_id=key,pose=dict(eligible_reference=True),playback=dict(release_seconds=i*3+2)) for i,key in enumerate(ids)])
        write(run/'results.json',result)
        write(run/'provenance.json',dict(sha256={'pose-model':'frozen-hash'}))
        names=['results.json','reference_candidates.npz','provenance.json']
        write(run/'checksums.json',{p:sha(run/p) for p in names})
        self.store.status(run,'completed',checksums_sha256=sha(run/'checksums.json'))
        built=[]
        info=enrol(self.store,run.name,ids,True,runtime=SimpleNamespace(build=lambda refs:built.append(len(refs))))
        self.assertEqual(built,[10])
        options=dict(result['settings'],profile_id=info['id'])
        with patch('courtvision.uploads.pipeline.asset_metadata',return_value=dict(sha256={'pose-model':'frozen-hash'})):
            saved,refs=load_compatible(self.store,options,'source')
            self.assertEqual(refs.shape,(10,48,17,3))
            self.assertFalse(assessment_allowed(saved,'source',10))
            self.assertTrue(assessment_allowed(saved,'source',32))
            with self.assertRaises(ValueError):load_compatible(self.store,dict(options,camera_setup='New angle'),'source')
        with patch('courtvision.uploads.pipeline.asset_metadata',return_value=dict(sha256={'pose-model':'different'})):
            with self.assertRaises(ValueError):load_compatible(self.store,options,'source')

    def test_bundled_reference_never_applies_to_arbitrary_upload(self):
        with self.assertRaisesRegex(ValueError,'exact 20-second'):
            load_compatible(self.store,dict(profile_id='bundled_sample_navy_v1'),'unrelated-video')

    def test_cancel_running_worker_and_interrupted_status(self):
        folder=self.store.create('runs',state='running')
        jobs=Jobs(self.store)
        self.addCleanup(jobs.shutdown)
        self.assertEqual(read(folder/'manifest.json')['state'],'interrupted')
        self.store.status(folder,'running')
        process=SimpleNamespace(pid=1234,poll=lambda:None,terminate=lambda:None,wait=lambda timeout:None)
        with patch.object(process,'terminate') as terminate, patch('psutil.Process',return_value=SimpleNamespace(children=lambda recursive:[])):
            jobs.processes[('runs',folder.name)]=process
            self.assertEqual(jobs.cancel('runs',folder.name)['state'],'cancelled')
            terminate.assert_called_once()
        self.assertTrue((folder/'cancel').exists())

    def test_cancelling_a_running_job_stops_its_child_processes(self):
        import psutil
        folder=self.store.create('runs',state='created')
        jobs=Jobs(self.store)
        self.addCleanup(jobs.shutdown)
        child=subprocess.Popen([sys.executable,'-c',
            'import subprocess,sys,time; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); print(p.pid,flush=True); time.sleep(60)'],
            stdout=subprocess.PIPE,text=True)
        descendant=int(child.stdout.readline().strip())
        jobs.processes[('runs',folder.name)]=child
        self.store.status(folder,'running')
        self.addCleanup(lambda:jobs.cancel('runs',folder.name))
        self.assertEqual(jobs.cancel('runs',folder.name)['state'],'cancelled')
        child.stdout.close()
        self.assertIsNotNone(child.poll())
        self.assertFalse(psutil.pid_exists(descendant))


if __name__=='__main__':unittest.main()
