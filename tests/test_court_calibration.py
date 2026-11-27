"""Court calibration fixes: slow (cloud) frame rates, the paint preview grid and corner-only upload preview."""
import unittest
from types import SimpleNamespace

import numpy as np

from app.live.court import LiveCourt, frame_interval, locate_shot
from courtvision.uploads.settings import check_corners, validate

POINTS = [[60, 210], [60, 60], [250, 60], [250, 210]]          # A B C D around the key
MEDIA = dict(width=320, height=240, frame_count=100)


def texture():
    return np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)


def calibrated(image):
    court = LiveCourt(True)
    pose = SimpleNamespace(frame_id=1, selection_id=None, selected=None, raw_keypoints=None)
    court.record(image, 10.0, pose, [])
    court.confirm(court.preview(1, POINTS)['preview_id'], True)
    return court, pose


def history(step, count):
    """A shooter standing still, observed every ``step`` seconds up to the release at t = 2.0."""
    raw = np.ones((17, 3)); raw[:, 2] = .9; raw[[15, 16], :2] = [[145, 195], [155, 195]]
    rows = []
    for i in range(count):
        p = dict(xyxy=[100, 20, 200, 200], confidence=.9, footpoint=[150, 200], court_xy=[.5, .5], mapping_status='mapped',
                 association=dict(reliable=True, id='track1'), position_estimate=dict(status='estimated', court_xy=[.5, .5]))
        rows.append(dict(time=round(2.0 - (count - 1 - i) * step, 6), selection=1, raw=raw.tolist(), box=[100, 20, 200, 200],
                         result=dict(calibration_id='cal1', registration=dict(valid=True), players=[p])))
    return rows


RELEASE = dict(status='associated_estimate', selection_id=1, release_seconds=2.0)


class SlowFrameRateTests(unittest.TestCase):
    def test_calibration_survives_cloud_frame_rate(self):
        image = texture()
        court, pose = calibrated(image)
        for k in range(1, 8):                       # ~2 processed frames per second, as on the free cloud CPU
            pose.frame_id = 1 + k
            court.record(image, 10.0 + k * .5, pose, [])
        view = court.snapshot([], [])
        self.assertTrue(view['valid'], view['status'])
        self.assertEqual(view['status'], 'Tracking calibrated paint.')

    def test_a_stalled_feed_still_requires_recalibration(self):
        image = texture()
        court, pose = calibrated(image)
        pose.frame_id = 2; court.record(image, 10.5, pose, [])
        pose.frame_id = 3; court.record(image, 12.0, pose, [])    # 1.5 s with no frame
        view = court.snapshot([], [])
        self.assertFalse(view['valid'])
        self.assertIn('recalibrate', view['status'])

    def test_frame_interval_is_measured_from_the_stream(self):
        self.assertAlmostEqual(frame_interval(history(.5, 7), 2.0), .5)
        self.assertAlmostEqual(frame_interval(history(1 / 30, 40), 2.0), 1 / 30, places=4)
        self.assertAlmostEqual(frame_interval(history(.5, 2), 2.0), 1 / 30)     # too few frames: 30 fps rules

    def test_shot_is_located_at_two_and_five_fps(self):
        for step in (.5, .2):
            out = locate_shot(history(step, 8), RELEASE)
            self.assertEqual(out['xy'], [.5, .5], step)

    def test_30_fps_policy_is_unchanged(self):
        self.assertEqual(locate_shot(history(1 / 30, 40), RELEASE)['xy'], [.5, .5])
        rows = history(1 / 30, 40)
        del rows[-12:-3]                              # a 0.3 s hole in a 30 fps stream is still a gap
        self.assertIsNone(locate_shot(rows, RELEASE)['xy'])

    def test_slow_stream_still_withholds_a_moving_or_hidden_shooter(self):
        rows = history(.5, 8)
        for row in rows:
            row['result']['players'][0]['footpoint'][0] += row['time'] * 200
        self.assertIsNone(locate_shot(rows, RELEASE)['xy'])
        rows = history(.5, 8)
        rows[-2]['raw'][15][2] = .1
        rows[-3]['raw'][15][2] = .1
        self.assertIsNone(locate_shot(rows, RELEASE)['xy'])


class PreviewGridTests(unittest.TestCase):
    def test_live_preview_returns_grid_through_the_clicked_corners(self):
        court = LiveCourt(True)
        court.record(texture(), 0, SimpleNamespace(frame_id=1), [])
        preview = court.preview(1, POINTS)
        grid = np.asarray(preview['outline'][0])              # side line u = 0: from A to B
        np.testing.assert_allclose(grid[0], POINTS[0], atol=.2)
        np.testing.assert_allclose(grid[-1], POINTS[1], atol=.2)
        baseline = np.asarray(preview['outline'][1])          # v = 0: baseline from A to D
        np.testing.assert_allclose(baseline[-1], POINTS[3], atol=.2)
        self.assertEqual(len(preview['outline']), 10)

    def test_upload_preview_needs_only_the_corners(self):
        fit = check_corners(POINTS, MEDIA)
        self.assertIn('H_court_to_image', fit['fit'])

    def test_crossed_corners_get_a_plain_instruction(self):
        with self.assertRaisesRegex(ValueError, 'Click them in order around it'):
            check_corners([POINTS[0], POINTS[2], POINTS[1], POINTS[3]], MEDIA)

    def test_starting_analysis_still_checks_the_whole_setup(self):
        settings = dict(setup_frame=0, model='gru', pose_enabled=False, court_enabled=True, calibration_confirmed=True,
                        corners=POINTS, hand='right')
        with self.assertRaisesRegex(ValueError, 'basket and shooting'):
            validate(settings, MEDIA)


if __name__ == '__main__':
    unittest.main()


class GroundContactTests(unittest.TestCase):
    """Side-on shooters and one-frame detector hiccups (seen on an uploaded clip) no longer hide planted feet."""
    def rows(self):
        return history(1 / 30, 40)

    def test_side_on_feet_with_normal_ankle_height_are_located(self):
        rows = self.rows()
        for row in rows:                       # ankles 8% of height above the box bottom and 9% behind its centre
            row['raw'][15][:2] = [150 - .09 * 180, 200 - .08 * 180]
            row['raw'][16][:2] = [150 - .09 * 180, 200 - .08 * 180]
        self.assertEqual(locate_shot(rows, RELEASE)['xy'], [.5, .5])

    def test_box_cut_off_above_the_feet_or_beside_them_is_withheld(self):
        for dx, dy in [(0, .06), (.2, -.05)]:  # ankles below the box bottom; ankles far to the side of it
            rows = self.rows()
            for row in rows:
                row['raw'][15][:2] = [150 + dx * 180, 200 + dy * 180]
                row['raw'][16][:2] = [150 + dx * 180, 200 + dy * 180]
            self.assertIsNone(locate_shot(rows, RELEASE)['xy'], (dx, dy))

    def test_one_frame_without_a_clear_shooter_is_skipped(self):
        rows = self.rows()
        rows[-3]['selection'] = None
        rows[-5]['result']['players'].append(dict(rows[-5]['result']['players'][0]))   # shooter boxed twice
        self.assertEqual(locate_shot(rows, RELEASE)['xy'], [.5, .5])

    def test_a_different_person_or_lost_calibration_still_stops_the_walk(self):
        for change in ('person', 'calibration'):
            rows = self.rows()
            for row in rows[:-2]:
                if change == 'person':
                    row['selection'] = 2
                else:
                    row['result']['registration']['valid'] = False
            self.assertIsNone(locate_shot(rows, RELEASE)['xy'], change)

    def test_a_long_shooter_dropout_is_still_a_gap(self):
        rows = self.rows()
        for row in rows[-10:-2]:               # ~0.27 s without the shooter
            row['selection'] = None
        self.assertIsNone(locate_shot(rows, RELEASE)['xy'])


class StaleSuspicionTests(unittest.TestCase):
    """The pinned court tracker can keep a position suppressed long after a suspected jump; a suspicion over 1 s is not a jump."""
    def rows(self, suppressed_for):
        rows = history(1 / 30, 60)
        for row in rows:
            if row['time'] > 2.0 - suppressed_for:
                estimate = row['result']['players'][0]['position_estimate']
                estimate.update(status='suppressed', court_xy=None)
        return rows

    def test_long_suppression_with_steady_visible_feet_is_located(self):
        self.assertEqual(locate_shot(self.rows(1.5), RELEASE)['xy'], [.5, .5])

    def test_a_recent_suspicion_is_still_respected(self):
        self.assertIsNone(locate_shot(self.rows(.5), RELEASE)['xy'])

    def test_moving_feet_are_still_refused_under_a_stale_suspicion(self):
        rows = self.rows(1.5)
        for row in rows:
            row['result']['players'][0]['footpoint'][0] += row['time'] * 200
        self.assertIsNone(locate_shot(rows, RELEASE)['xy'])
