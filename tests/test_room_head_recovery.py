"""Evidence boundaries for room recovery; no learned outcome rules."""
import unittest
from unittest.mock import patch
from courtvision.core import Detection
from courtvision.room_tracking import recovery_head_detections
from test_dashboard_live import fixture, LiveSession


class RoomHeadRecoveryTests(unittest.TestCase):
    hoop = (100, 100, 140, 130)

    def player(self, confidence=.3, box=(95, 75, 145, 225)):
        return Detection('player', confidence, box)

    def ball(self, x=120, y=95):
        return Detection('ball', .9, (x-3, y-3, x+3, y+3))

    def test_recovers_measured_approach_without_mutating_input(self):
        ball, player = self.ball(), self.player()
        ds = [ball, player, Detection('hoop', .9, self.hoop)]
        out = recovery_head_detections(ds, self.hoop)
        self.assertEqual(out, [ball, ds[2]])
        self.assertEqual(len(ds), 3)
        self.assertIs(out[0], ball)

    def test_confident_players_and_other_head_boxes_remain(self):
        for p in [self.player(.5), self.player(.95),
                  self.player(box=(200,75,250,225)),
                  self.player(box=(95,110,145,260))]:
            ds=[self.ball(),p]
            self.assertEqual(recovery_head_detections(ds,self.hoop),ds)

    def test_at_rim_and_post_contact_keep_head_filter(self):
        for y in [100, 105, 115]:
            ds=[self.ball(y=y),self.player(box=(95,75,145,325))]
            self.assertEqual(recovery_head_detections(ds,self.hoop),ds)

    def test_no_hoop_ball_or_invalid_width_does_not_relax_filter(self):
        ds=[self.ball(),self.player()]
        for h in [None,(100,100,100,130)]:
            self.assertEqual(recovery_head_detections(ds,h),ds)
        self.assertEqual(recovery_head_detections([ds[1]],self.hoop),[ds[1]])

    def test_ball_outside_head_or_basket_neighbourhood_keeps_filter(self):
        for b in [self.ball(x=180),self.ball(y=70)]:
            ds=[b,self.player(box=(90,75,190,225))]
            self.assertEqual(recovery_head_detections(ds,self.hoop),ds)

    def test_court_and_primary_tracker_never_call_room_exemption(self):
        ds=[self.ball(),self.player(),Detection('hoop',.9,self.hoop)]
        with patch('courtvision.live_recovery.recovery_head_detections',side_effect=AssertionError('Unexpected room path')):
            court=LiveSession(fixture(),1280,'cnn',room_recovery=False)
            court.update_detections(ds,1)
            room=LiveSession(fixture(),1280,'cnn',room_recovery=True)
            room.recovery.primary.update(30,ds)

    def test_room_secondary_uses_exemption_and_stop_remains_idempotent(self):
        ds=[self.ball(),self.player(),Detection('hoop',.9,self.hoop)]
        with patch('courtvision.live_recovery.recovery_head_detections',wraps=recovery_head_detections) as guard:
            room=LiveSession(fixture(),1280,'cnn',room_recovery=True)
            room.update_detections(ds,1)
            self.assertEqual(guard.call_count,1)
            final=room.finish()
            self.assertEqual(final,room.finish())
            self.assertEqual(final['pending'],0)


if __name__ == '__main__':
    unittest.main()
