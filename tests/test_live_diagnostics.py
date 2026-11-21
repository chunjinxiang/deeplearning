"""Logging must preserve the live path and survive unwritable storage."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from app.live.service import DashboardLiveService
from app.live.diagnostics import LiveDiagnostics
from courtvision.core import Detection
from test_dashboard_live import fixture, LiveSession


class DiagnosticsTests(unittest.TestCase):
    def test_pose_readiness_is_logged_without_identity_or_joint_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);log=LiveDiagnostics(root/'logs',root,'cnn','cpu',{})
            pose=dict(enabled=True,available=True,selected_box=[1,2,3,4],keypoints=[[123,456,.9]])
            feedback=dict(enabled=True,name='Private player',usable_references=1,
                          events=[dict(event_id=7,status='associated_estimate',eligible_reference=True,shooter='Private player')])
            log.pose_state(1,pose,feedback);log.pose_state(2,pose,feedback)
            pose['selected_box']=None;log.pose_state(3,pose,feedback);log.close()
            data=log.path.read_text();rows=[json.loads(x) for x in data.splitlines() if json.loads(x)['kind']=='pose_state']
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['visible_joints'],1)
            self.assertTrue(rows[0]['selected']);self.assertFalse(rows[1]['selected'])
            self.assertNotIn('Private player',data);self.assertNotIn('keypoints',data);self.assertNotIn('456',data)
    def test_on_off_equal_and_replay_and_stop_idempotent(self):
        results = []
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for enabled in ('0', '1'):
                model=fixture()
                calls=[]
                model.detector.predict=lambda im: calls.append(1) or [Detection('ball',.7,(4,4,8,8))]
                service=DashboardLiveService('cpu', loader=lambda:(model,LiveSession))
                payload=cv2.imencode('.jpg',np.zeros((32,32,3),np.uint8))[1].tobytes()
                with patch.dict(os.environ,{'COURTVISION_LIVE_DIAGNOSTICS':enabled}), patch('app.live.service.ROOT',root):
                    token=service.start('gru')['token']
                    views=[service.frame(token,t,payload) for t in (0,.1,.2)]
                    # Genuine pending cutoff must be preserved through Stop.
                    r=service.session.recovery
                    r.primary.pending.append((0,100,(10,10,20,20)))
                    final=service.stop(token)
                    self.assertEqual(final,service.stop(token))
                    self.assertEqual(len(calls),3)
                    results.append((views,final))
            self.assertEqual(results[0],results[1])
            logs=list((root/'outputs/live_diagnostics').glob('*.jsonl'))
            self.assertEqual(len(logs),1)
            rows=[json.loads(x) for x in logs[0].read_text().splitlines()]
            self.assertEqual([r['kind'] for r in rows],['start','frame','frame','frame','finish'])
            self.assertNotIn(token,logs[0].read_text())
            replay=LiveSession(fixture(),32,'gru')
            for row in rows[1:-1]:
                ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in row['accepted_detections']]
                self.assertEqual(replay.update_detections(ds,row['seconds']),row['view'])

    def test_unwritable_and_write_failure_do_not_raise(self):
        with tempfile.TemporaryDirectory() as temp:
            blocked=Path(temp)/'file';blocked.write_text('file')
            log=LiveDiagnostics(blocked,Path(temp),'gru','cpu',{})
            self.assertIsNone(log.file)
            log.finish({})
            log=LiveDiagnostics(Path(temp)/'logs',Path(temp),'cnn','cpu',{})
            log.bytes_written=100_000_000
            log.write({'kind':'frame'})
            self.assertIsNone(log.file)

    def test_restart_and_shutdown_close_logs(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,{'COURTVISION_LIVE_DIAGNOSTICS':'1'}), patch('app.live.service.ROOT',Path(temp)):
            model=fixture();service=DashboardLiveService('cpu',loader=lambda:(model,LiveSession))
            payload=cv2.imencode('.jpg',np.zeros((32,32,3),np.uint8))[1].tobytes()
            token=service.start('gru')['token'];service.frame(token,0,payload)
            first=service.diagnostics
            token=service.start('cnn')['token']
            self.assertIsNone(first.file)
            service.frame(token,0,payload);service.shutdown()
            rows=[json.loads(x) for x in service.diagnostics.path.read_text().splitlines()]
            self.assertEqual(rows[-1]['reason'],'shutdown')
            self.assertTrue(rows[-1]['view']['closed'])

if __name__=='__main__':unittest.main()
