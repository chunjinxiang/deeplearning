"""The adapter must preserve predictions and refuse unsupported joins/locations."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import cv2
import numpy as np

from courtvision.backend import CourtVisionService, BackendError
from courtvision.backend.shots import ShotContext
from courtvision.court_registration_v2.video_tracking import NAMES
from integration.bridge import join_recorded, tick_to_source_frame


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.source='a'*64
        self.ctx=ShotContext(SimpleNamespace(sha256=self.source,fps=30),0,100,
            lambda f:dict(registration=dict(valid=False),players=[]),session_id='session',run_id='run')
        self.events=[dict(prediction_id='shot1',start_tick=0,end_tick=90,emitted_tick=90,predicted='made')]
        self.pose=dict(source_sha256=self.source,events=[dict(shot_id='shot1',source_sha256=self.source,
            release_frame=30,release_timestamp=1.0,status='scored_provisional_profile',card=dict(score=75))])

    def test_time_grid_and_clip_offset(self):
        self.assertEqual(tick_to_source_frame(60,60),120)
        self.assertEqual(tick_to_source_frame(60,29.97,offset_seconds=10),360)
        for value in [-1,True,1.5]:
            with self.assertRaises(ValueError):tick_to_source_frame(value,30)
        with self.assertRaises(ValueError):tick_to_source_frame(1,float('nan'))

    def test_prediction_unchanged_and_pose_is_sidecar(self):
        before=deepcopy(self.events)
        r=join_recorded(self.events,self.ctx,self.source,self.pose)
        self.assertEqual(self.events,before)
        self.assertEqual(r['events'][0]['outcome'],'made')
        self.assertNotIn('card',r['events'][0])
        self.assertEqual(r['pose_by_shot']['shot1']['card']['score'],75)
        self.assertEqual(r['duplicate_import'],dict(added=0,duplicates=1,total=1))

    def test_no_profile_or_calibration_does_not_erase_shot(self):
        r=join_recorded(self.events,self.ctx,self.source)
        self.assertEqual(r['summary']['overall']['made'],1)
        self.assertIsNone(r['events'][0]['release_court_xy'])
        self.assertEqual(r['summary']['overall']['unlocalized_events'],1)

    def test_unknown_is_not_miss_and_zero_denominator_is_null(self):
        self.events[0]['predicted']='insufficient track'
        r=join_recorded(self.events,self.ctx,self.source)
        self.assertEqual(r['summary']['overall']['unknown'],1)
        self.assertEqual(r['summary']['overall']['missed'],0)
        self.assertIsNone(r['summary']['overall']['shooting_percentage'])

    def test_wrong_source_rejected(self):
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,'b'*64)
        self.pose['source_sha256']='b'*64
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,self.source,self.pose)

    def test_duplicate_or_orphan_pose_rejected(self):
        self.pose['events'].append(deepcopy(self.pose['events'][0]))
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,self.source,self.pose)
        self.pose['events']=self.pose['events'][:1];self.pose['events'][0]['shot_id']='different'
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,self.source,self.pose)

    def test_duplicate_shots_rejected(self):
        with self.assertRaises(ValueError):join_recorded(self.events*2,self.ctx,self.source)

    def test_bad_outcome_rejected(self):
        self.events[0]['predicted']='probably_in'
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,self.source)

    def test_bad_release_and_stale_location_rejected(self):
        self.pose['events'][0]['release_frame']=91
        with self.assertRaises(ValueError):join_recorded(self.events,self.ctx,self.source,self.pose)
        self.pose['events'][0]['release_frame']=30
        with self.assertRaises(ValueError):
            join_recorded(self.events,self.ctx,self.source,self.pose,
                          release_associations={'shot1':dict(release_frame=20,shooter_track_id='old')})

    def test_pose_player_name_is_not_a_court_track(self):
        self.pose['events'][0]['player']='navy'
        r=join_recorded(self.events,self.ctx,self.source,self.pose)
        self.assertIsNone(r['events'][0]['shooter_track_id'])

    def test_out_of_range_decision_rejected(self):
        self.events[0]['emitted_tick']=101
        with self.assertRaises(BackendError):join_recorded(self.events,self.ctx,self.source)

    def test_confirmed_mapping_and_idempotent_backend_import(self):
        # Generated fixture: this proves plumbing, never real court accuracy.
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);path=folder/'fixture.avi'
            im=np.random.default_rng(4).integers(40,210,(240,320,3),dtype=np.uint8)
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(320,240))
            self.assertTrue(writer.isOpened())
            for _ in range(8):writer.write(im)
            writer.release()
            service=CourtVisionService(folder/'service')
            try:
                session=service.create_session(path);sid=session['session_id']
                points={n:dict(x=x,y=y,visibility='visible') for n,(x,y) in zip(NAMES,[(80,65),(240,65),(80,170),(240,170)])}
                preview=service.preview_calibration(sid,0,points)
                service.confirm_calibration(sid,preview_id=preview['preview_id'],orientation_confirmed=True,reviewer='generated fixture')
                detection=dict(xyxy=[140,85,180,117.5],confidence=.9)
                service.process_video(sid,end_frame=7,external_detections={f:[detection] for f in range(8)})
                ctx=service._shot_context(service._session(sid))
                row=ctx.get_result(6)
                person=next(p for p in row['players'] if p['association']['reliable'])
                source=ctx.video.sha256
                events=[dict(prediction_id='fixture1',start_tick=0,end_tick=7,emitted_tick=7,predicted='made')]
                poses=dict(source_sha256=source,events=[dict(shot_id='fixture1',source_sha256=source,release_frame=6,release_timestamp=.2)])
                joined=join_recorded(events,ctx,source,poses,release_associations={
                    'fixture1':dict(release_frame=6,shooter_track_id=person['association']['id'])})
                self.assertIsNotNone(joined['events'][0]['release_court_xy'])
                document=dict(schema_version='1.1',source_sha256=source,run_id=ctx.run_id,events=joined['events'])
                first=service.import_shots(sid,document)
                second=service.import_shots(sid,document)
                self.assertEqual(second['summary']['overall']['total_events'],1)
                self.assertEqual(first['summary']['overall']['made'],1)
            finally:service.close()


if __name__=='__main__':unittest.main()
