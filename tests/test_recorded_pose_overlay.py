"""Read-only pose presentation: provenance, gaps, identity and coordinates."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from fastapi.testclient import TestClient
from app.recorded.data import ROOT,load_review,digest
from app.recorded.pose_overlay import load_pose_overlay,display_frames,validate_arrays,MANIFEST,local_overlay_directory
from app.recorded.server import create_app


class RecordedPoseOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.review=load_review()

    def test_real_cache_does_not_change_feedback_or_results(self):
        before=deepcopy(self.review)
        p=load_pose_overlay(self.review,'all_frames_001')
        self.assertEqual(p['status'],'available')
        self.assertEqual(p['source_size'],[3840,2160])
        self.assertEqual(p['extractor'],'yolo11m-pose')
        self.assertTrue(p['frames'])
        json.dumps(p,allow_nan=False)
        self.assertEqual(before,self.review)
        self.assertTrue(all(0<=j[0]<=1 and 0<=j[1]<=1 for f in p['frames'] for j in f['joints'] if j))

    def test_ambiguous_and_failed_tracks_are_withheld(self):
        for sid in ['all_frames_003','all_frames_028','all_frames_040']:
            p=load_pose_overlay(self.review,sid)
            self.assertEqual(p['status'],'unavailable');self.assertEqual(p['frames'],[])
        self.assertIsNone(self.review['records'][2]['pose']['consistency_score'])

    def test_read_only_endpoint_and_unknown_shot(self):
        client=TestClient(create_app(self.review))
        self.assertEqual(client.get('/api/shots/all_frames_001/pose').status_code,200)
        self.assertEqual(client.get('/api/shots/no-shot/pose').status_code,404)
        self.assertEqual(client.post('/api/shots/all_frames_001/pose',json={}).status_code,405)

    def test_missing_manifest_reports_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_pose_overlay(self.review,'all_frames_001',tmp)['status'],'unavailable')

    def test_wrong_snapshot_and_modified_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/MANIFEST;p.parent.mkdir(parents=True)
            manifest=dict(source_sha256='wrong',snapshot_sha256='wrong',shots={})
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_pose_overlay(self.review,'all_frames_001',root)
            cache=root/'test.npz';cache.write_bytes(b'changed')
            manifest.update(source_sha256=self.review['source_sha256'],snapshot_sha256=self.review['snapshot_sha256'],
                shots={'all_frames_001':dict(cache='test.npz',sha256='bad',status='available')})
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_pose_overlay(self.review,'all_frames_001',root)

    def test_local_overlays_require_eligible_shot_matching_snapshot_and_verified_file(self):
        sid = 'all_frames_001'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registered = json.loads((ROOT / MANIFEST).read_text())
            path = root / MANIFEST
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(registered))
            folder = local_overlay_directory(root, self.review['source_sha256'])
            files = folder / 'files'
            files.mkdir(parents=True)
            z = folder / 'example.npz'
            frame = np.array([50])
            quality = dict(shot_uid=sid, video_id=self.review['source_name'], status='ok', ambiguous=False)
            np.savez(z, model='yolo11m-pose', quality=json.dumps(quality), frame_indices=frame,
                     times=frame/self.review['fps'], keypoints=np.ones((1, 17, 3)), boxes=[[0, 0, 100, 100]])
            sha = digest(z)
            cache = files / (sha + '.npz')
            z.rename(cache)
            local = {k: registered[k] for k in ('source_sha256', 'snapshot_sha256', 'selection_sha256')}
            local['shots'] = {sid: sha, 'all_frames_003': sha}
            inventory = folder / 'manifest.json'
            inventory.write_text(json.dumps(local))
            response = load_pose_overlay(self.review, sid, root)
            self.assertEqual(response['provenance'], 'regenerated')
            self.assertEqual(response['frames'][0]['frame'], 50)
            self.assertEqual(load_pose_overlay(self.review, 'all_frames_003', root)['status'], 'unavailable')
            inventory.write_text(json.dumps({**local, 'selection_sha256': 'other'}))
            with self.assertRaisesRegex(ValueError, 'shot selection'):
                load_pose_overlay(self.review, sid, root)
            inventory.write_text(json.dumps(local))
            cache.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'keypoints changed'):
                load_pose_overlay(self.review, sid, root)

    def test_hidden_joints_and_invalid_boxes_stay_gaps(self):
        points=np.tile([100.,50.,.9],(2,17,1));points[0,0]=[np.nan,np.nan,np.nan]
        points[0,1,2]=.2;points[0,2,0]=300
        z=dict(frame_indices=np.array([1,2]),times=np.array([1/30,2/30]),keypoints=points,
            boxes=np.array([[0,0,200,100],[np.nan]*4]))
        rows=display_frames(z,200,100)
        self.assertEqual(rows[0]['joints'][3],[.5,.5,.9])
        self.assertEqual(rows[0]['joints'][:3],[None,None,None])
        self.assertTrue(all(j is None for j in rows[1]['joints']))
        json.dumps(rows,allow_nan=False)

    def test_cache_timeline_and_identity_must_match(self):
        z=dict(frame_indices=np.array([1,2]),times=np.array([1/30,2/30]),keypoints=np.zeros((2,17,3)),
            boxes=np.zeros((2,4)),quality=json.dumps(dict(shot_uid='s',video_id='v.mov')))
        validate_arrays(z,'s','v.mov',30)
        with self.assertRaises(ValueError):validate_arrays(z,'other','v.mov',30)
        z['times'][0]+=1
        with self.assertRaises(ValueError):validate_arrays(z,'s','v.mov',30)

    def test_overlay_never_extends_past_selected_replay_window(self):
        p=load_pose_overlay(self.review,'all_frames_001');window=self.review['records'][0]['playback']
        self.assertTrue(all(window['start_seconds']<=f['time']<=window['end_seconds'] for f in p['frames']))


if __name__=='__main__':unittest.main()
