"""Shot-finding fixes found on an uploaded clip: a fake ball fixed on the rim, and a rim crossing hidden by the net."""
import unittest

from app.live.regions import ShootingRegions, StaticRimBall
from courtvision.core import Detection, ShotConfig, TrackPoint
from courtvision.live_recovery import HiddenCrossingRimTop
from courtvision.scoring import RimTopAnalyzer

BASKET = [424, 167, 488, 222]


def ball(x, y, confidence=.9, size=20):
    return Detection('ball', confidence, (x-size/2, y-size/2, x+size/2, y+size/2))


class StaticRimBallTests(unittest.TestCase):
    def run_frames(self, make, seconds=2.0, fps=30):
        f = StaticRimBall()
        kept = []
        for i in range(int(seconds*fps)):
            t = i/fps
            kept.append((t, f.filter(make(t), BASKET, t)))
        return f, kept

    def test_still_low_confidence_ball_at_the_rim_is_dropped_after_one_second(self):
        phantom = ball(429, 179, .15)
        f, kept = self.run_frames(lambda t: [phantom])
        self.assertTrue(all(k == [phantom] for t, k in kept if t < .9))
        self.assertTrue(all(k == [] for t, k in kept if t >= 1.0))

    def test_real_ball_passing_the_rim_is_kept_while_the_phantom_is_dropped(self):
        phantom = ball(429, 179, .15)
        flight = lambda t: ball(560-60*t, 400-150*t, .9)              # moving ball, crossing the basket area
        f, kept = self.run_frames(lambda t: [phantom, flight(t)])
        for t, k in kept:
            self.assertIn(flight(t), k)
            if t >= 1.0:
                self.assertNotIn(phantom, k)

    def test_confident_or_distant_still_balls_are_kept(self):
        for still in (ball(429, 179, .8), ball(150, 600, .15)):        # confident at the rim; low-confidence far away
            f, kept = self.run_frames(lambda t: [still])
            self.assertTrue(all(k == [still] for _, k in kept), still)
            self.assertEqual(f.suppressed, 0)

    def test_regions_filter_unchanged_without_timestamps(self):
        regions = ShootingRegions(True)
        regions.basket, regions.shooting = BASKET, [0, 0, 1280, 720]
        phantom = ball(429, 179, .15)
        for _ in range(60):
            self.assertIn(phantom, regions.filter([phantom]))
        for i in range(60):
            out = regions.filter([phantom], i/30)
        self.assertNotIn(phantom, out)


def points(rows):
    return [TrackPoint(frame, x, y) for frame, x, y in rows]


class HiddenCrossingTests(unittest.TestCase):
    config = ShotConfig(max_gap=6, below_margin=.35, cooldown_frames=15, lost_timeout_frames=30, timeout_frames=90)
    hoop = tuple(BASKET)

    def feed(self, analyzer, rows):
        out = []
        for p in points(rows):
            result = analyzer.update(p, self.hoop)
            if result:
                out.append(result)
        return out

    def test_crossing_hidden_by_the_net_closes_the_attempt(self):
        rows = [(0, 470, 140), (2, 460, 135), (4, 450, 150), (6, 445, 160),     # above the rim
                (20, 455, 240), (22, 460, 260)]                                  # 14-frame gap, then well below
        events = self.feed(HiddenCrossingRimTop(self.config), rows)
        self.assertEqual([(e.outcome, e.reason, e.end_frame) for e in events], [('unknown', 'crossing_hidden', 20)])
        self.assertEqual(self.feed(RimTopAnalyzer(self.config), rows), [])       # the old rule kept it open

    def test_observed_crossing_is_unchanged(self):
        rows = [(0, 470, 140), (2, 460, 150), (4, 456, 160), (6, 455, 175), (8, 455, 195), (10, 455, 215)]
        new = self.feed(HiddenCrossingRimTop(self.config), rows)
        old = self.feed(RimTopAnalyzer(self.config), rows)
        self.assertEqual([(e.outcome, e.reason, e.end_frame) for e in new], [(e.outcome, e.reason, e.end_frame) for e in old])
        self.assertEqual(new[0].reason, 'downward_inside_crossing')

    def test_gap_that_ends_above_the_rim_keeps_the_attempt_open(self):
        rows = [(0, 470, 140), (2, 460, 135), (16, 450, 150), (18, 448, 155)]
        analyzer = HiddenCrossingRimTop(self.config)
        self.assertEqual(self.feed(analyzer, rows), [])
        self.assertIsNotNone(analyzer.active)


if __name__ == '__main__':
    unittest.main()


class DuplicateBallTests(unittest.TestCase):
    def test_one_ball_boxed_twice_is_kept_once(self):
        from app.live.regions import merge_duplicate_balls
        a, b = ball(420, 369, .85, 20), ball(425, 370, .21, 30)
        self.assertEqual(merge_duplicate_balls([b, a]), [a])

    def test_two_real_balls_are_both_kept(self):
        from app.live.regions import merge_duplicate_balls
        a, b = ball(420, 369, .85, 20), ball(470, 300, .6, 20)
        self.assertEqual(sorted(merge_duplicate_balls([a, b]), key=lambda d: d.center), sorted([a, b], key=lambda d: d.center))
