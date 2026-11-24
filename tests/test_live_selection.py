"""Live shooter selection through realistic synthetic scenes (docs/data/live_select_v1): painted shirts on real image frames, the dashboard's
player boxes (with the duplicate boxes the shooting detector gives) and a pose model's skeletons. Every test counts wrong switches: a selected
box or drawn skeleton that belongs to another person."""
import unittest
from types import SimpleNamespace

import numpy as np

from app.live.pose import SelectedPersonPreview
from test_dashboard_live import ROOT
from test_pose_live_assoc import frame_with, person

RED, BLUE = (40, 40, 220), (220, 90, 30)


class Scene:
    """People as {name: (x, y, shirt)}; ``duplicate`` adds a nested lower-body box around a person, as in demo11."""
    def __init__(self):
        self.people, self.duplicate, self.pose_visible = {}, set(), set()

    def frame(self):
        return frame_with(*[((x, y), shirt) for x, y, shirt in self.people.values()])

    def boxes(self):
        out = []
        for name, (x, y, _) in self.people.items():
            box, _ = person(x, y)
            out.append(['player', *box.tolist()])
            if name in self.duplicate:
                out.append(['player', box[0] + 8, box[1] + 0.35 * (box[3] - box[1]), box[2] - 10, box[3] + 2])
        return out

    def poses(self, _image=None):
        return [{'box': person(x, y)[0].tolist(), 'keypoints': person(x, y)[1].tolist()} for name, (x, y, _) in self.people.items()
                if name in self.pose_visible]

    def owner(self, box):
        """The person whose own box overlaps ``box`` most (for counting wrong switches)."""
        from courtvision.pose.live_assoc import iou
        return max(self.people, key=lambda n: iou(person(*self.people[n][:2])[0], box)) if box is not None and self.people else None


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.preview = SelectedPersonPreview(SimpleNamespace(predict=self.scene.poses), True)
        self.wrong = 0

    def run_frames(self, times, step=None):
        views = []
        for t in times:
            if step:
                step(t)
            image = self.scene.frame()
            view = self.preview.update(image, t, self.scene.boxes())
            if view['selected_box'] is not None and self.scene.owner(view['selected_box']) != 'shooter':
                self.wrong += 1
            if view['keypoints'] and self.scene.owner(view['selected_box']) != 'shooter':
                self.wrong += 1
            views.append(view)
        return views

    def select_shooter(self, t=0.0):
        view = self.preview.update(self.scene.frame(), t, self.scene.boxes())
        index = next(p['id'] for p in view['people'] if self.scene.owner(p['box']) == 'shooter')
        return self.preview.select(view['frame_id'], index)

    def test_duplicate_boxes_while_bending_keep_the_selection_on_every_frame(self):
        self.scene.people = {'shooter': (400, 400, RED)}
        self.scene.pose_visible = {'shooter'}
        self.select_shooter()

        def bend(t):
            self.scene.duplicate = {'shooter'} if int(t * 10) % 3 else set()     # the nested box comes and goes, as in demo11
        views = self.run_frames(np.arange(1, 91) / 30, bend)
        self.assertTrue(all(v['selected_box'] is not None for v in views))
        self.assertTrue(any(v['merged_duplicates'] for v in views))
        self.assertEqual(self.wrong, 0)

    def test_two_people_crossing_are_refused_and_never_switched(self):
        self.scene.people = {'shooter': (300, 400, RED), 'other': (900, 400, BLUE)}
        self.scene.pose_visible = {'shooter', 'other'}
        self.select_shooter()

        def walk(t):                                                               # the other player walks through the shooter
            self.scene.people['other'] = (900 - 600 * min(t, 1.5) / 1.5, 400, BLUE)
        views = self.run_frames(np.arange(1, 91) / 30, walk)
        self.assertEqual(self.wrong, 0)
        overlapped = [v for v in views if v['unclear_overlaps']]
        self.assertTrue(overlapped and all(v['selected_box'] is None and v['keypoints'] == [] for v in overlapped))
        self.assertIn(SelectedPersonPreview.UNCLEAR, [v['status'] for v in views])

    def test_one_skeleton_but_a_box_beside_it_is_not_merged(self):
        # The pose model misses a second person standing close: their box isn't explained by the shooter's skeleton.
        self.scene.people = {'shooter': (400, 400, RED), 'other': (470, 400, BLUE)}
        self.scene.pose_visible = {'shooter'}
        view = self.preview.update(self.scene.frame(), 0, self.scene.boxes())
        with self.assertRaises(ValueError):
            self.preview.select(view['frame_id'], 1)

    def test_a_duplicate_with_another_shirt_colour_is_not_merged(self):
        self.scene.people = {'shooter': (400, 400, RED)}
        self.scene.pose_visible = {'shooter'}
        self.select_shooter()
        self.run_frames(np.arange(1, 31) / 30)                                     # the shirt colour is learned
        self.scene.people['shooter'] = (400, 400, BLUE)                            # same place and skeleton, another shirt
        self.scene.duplicate = {'shooter'}
        view = self.run_frames([31 / 30])[0]
        self.assertIsNone(view['selected_box'])
        self.assertEqual(view['merged_duplicates'], 0)

    def test_leaving_the_view_for_over_a_second_drops_it_and_reentry_is_not_picked(self):
        self.scene.people = {'shooter': (400, 400, RED)}
        self.scene.pose_visible = {'shooter'}
        self.select_shooter()
        self.run_frames(np.arange(1, 31) / 30)
        gone = self.scene.people.pop('shooter')

        def come_back(t):
            if t >= 2.6:
                self.scene.people['shooter'] = gone
        views = self.run_frames(np.arange(31, 100) / 30, come_back)
        self.assertEqual(views[-1]['status'], SelectedPersonPreview.LOST)
        self.assertTrue(all(v['selected_box'] is None for v in views if v['frame_id'] and self.scene.people))
        self.assertEqual(self.wrong, 0)

    def test_a_short_detection_gap_is_refound_by_shirt_colour(self):
        self.scene.people = {'shooter': (400, 400, RED), 'other': (1000, 400, BLUE)}
        self.scene.pose_visible = {'shooter', 'other'}
        self.select_shooter()
        self.run_frames(np.arange(1, 31) / 30)
        boxes = self.scene.boxes
        self.scene.boxes = lambda: [b for b in boxes() if self.scene.owner(b[1:]) != 'shooter']   # occluded: no box and no pose
        self.scene.pose_visible = {'other'}
        hidden = self.run_frames(np.arange(31, 40) / 30)
        self.scene.boxes, self.scene.pose_visible = boxes, {'shooter', 'other'}
        back = self.run_frames(np.arange(40, 50) / 30)
        self.assertTrue(all(v['selected_box'] is None and v['keypoints'] == [] for v in hidden))
        self.assertIsNotNone(back[-1]['selected_box'])
        self.assertEqual(self.wrong, 0)

    def test_a_detector_miss_with_the_pose_still_seen_keeps_the_shooter_by_colour(self):
        # Close to the camera, the shooting detector loses the shooter's box while the pose model still sees them.
        self.scene.people = {'shooter': (400, 400, RED), 'other': (1000, 400, BLUE)}
        self.scene.pose_visible = {'shooter', 'other'}
        self.select_shooter()
        self.run_frames(np.arange(1, 31) / 30)
        boxes = self.scene.boxes
        self.scene.boxes = lambda: [b for b in boxes() if self.scene.owner(b[1:]) != 'shooter']
        missed = self.run_frames(np.arange(31, 45) / 30)
        self.assertTrue(all(v['selected_box'] is not None for v in missed))
        self.scene.people['shooter'] = (400, 400, BLUE)                            # another shirt in that place: not taken
        swapped = self.run_frames(np.arange(45, 50) / 30)
        self.assertTrue(all(v['selected_box'] is None for v in swapped))
        self.assertEqual(self.wrong, 0)

    def test_ten_frames_a_second_keeps_duplicates_and_refuses_crossings(self):
        self.scene.people = {'shooter': (300, 400, RED), 'other': (900, 400, BLUE)}
        self.scene.pose_visible = {'shooter', 'other'}
        self.scene.duplicate = {'shooter'}
        self.select_shooter()

        def walk(t):
            self.scene.people['other'] = (900 - 600 * min(t, 2.0) / 2.0, 400, BLUE)
        views = self.run_frames(np.arange(1, 31) / 10, walk)                       # 3 s at 10 fps
        self.assertIsNotNone(views[2]['selected_box'])                             # duplicates kept before the crossing
        self.assertEqual(self.wrong, 0)

    def test_stop_and_restart_start_with_no_selection(self):
        self.scene.people = {'shooter': (400, 400, RED)}
        self.scene.pose_visible = {'shooter'}
        self.select_shooter()
        self.assertEqual(self.preview.snapshot(closed=True)['keypoints'], [])
        restarted = SelectedPersonPreview(SimpleNamespace(predict=self.scene.poses), True)
        view = restarted.update(self.scene.frame(), 0, self.scene.boxes())
        self.assertIsNone(view['selected_box'])
        self.assertEqual(view['tracking'], 'idle')


class ReasonTests(unittest.TestCase):
    def test_every_known_rejection_falls_in_one_of_the_four_categories(self):
        import re
        from courtvision.pose import live_assoc
        import inspect
        from app.live import form, matching
        raw = set(live_assoc.CATEGORY_OF)
        for text in (inspect.getsource(matching), inspect.getsource(form.sequence_for_event)):   # every shot rejection the dashboard writes
            raw |= {m for m in re.findall(r"'([A-Z][^']{20,}[.])'", text) if 'estimate' not in m and 'connect uniquely' not in m}
        for reason in sorted(raw):
            category, hint = live_assoc.reason_category(reason)
            self.assertIn(category, live_assoc.CATEGORIES, reason)
            self.assertTrue(hint)
        self.assertEqual(live_assoc.reason_category('62% of window frames incomplete')[0], 'not enough pose coverage')

    def test_explain_adds_a_category_only_to_rejected_shots(self):
        from app.live.form import explain
        self.assertEqual(explain({'status': 'unmatched', 'reason': 'No selected person with usable release evidence.', 'card': None})['reason_category'],
                         'selection lost')
        self.assertEqual(explain({'status': 'associated_estimate', 'reason': 'ok', 'pose_reason': 'wrist never above shoulder', 'card': None})['reason_category'],
                         'release not found')
        self.assertIsNone(explain({'status': 'associated_estimate', 'reason': 'ok', 'pose_reason': '', 'card': {'score': 70}})['reason_category'])
        self.assertIsNone(explain({'status': 'associated_estimate', 'pose_reason': 'Usable reference candidate. After Stop, review.', 'card': None})['reason_category'])


if __name__ == '__main__':
    unittest.main()
