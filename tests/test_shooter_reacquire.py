"""Uploaded videos: a shooter who leaves the frame is re-selected only when exactly one person with their shirt colour returns."""
import unittest

import numpy as np

from app.live.pose import SelectedPersonPreview

RED, BLUE = (40, 40, 220), (220, 80, 30)      # BGR shirt colours


def person(x, y=250, shirt=RED, h=300, w=120):
    """A player box and a plausible 17-joint skeleton with the torso inside the shirt-coloured area."""
    box = [x, y, x + w, y + h]
    cx = x + w / 2
    joints = {0: (cx, y + 20), 1: (cx - 8, y + 15), 2: (cx + 8, y + 15), 3: (cx - 15, y + 20), 4: (cx + 15, y + 20),
              5: (x + 25, y + 70), 6: (x + w - 25, y + 70), 7: (x + 15, y + 120), 8: (x + w - 15, y + 120),
              9: (x + 12, y + 165), 10: (x + w - 12, y + 165), 11: (x + 32, y + 165), 12: (x + w - 32, y + 165),
              13: (x + 32, y + 225), 14: (x + w - 32, y + 225), 15: (x + 32, y + 285), 16: (x + w - 32, y + 285)}
    keypoints = np.array([[*joints[i], .95] for i in range(17)], float)
    return dict(box=box, keypoints=keypoints, shirt=shirt)


def frame(people):
    image = np.full((720, 1280, 3), 90, np.uint8)
    for p in people:
        x1, y1, x2, y2 = map(int, p['box'])
        image[y1:y2, x1:x2] = (60, 60, 60)
        image[y1 + 60:y1 + 175, x1 + 10:x2 - 10] = p['shirt']          # shirt covers shoulders to hips
    return image


class FakePose:
    imgsz = 1280

    def __init__(self):
        self.people = []

    def predict(self, image):
        return [dict(box=list(p['box']), keypoints=p['keypoints'].copy()) for p in self.people]


def step(preview, detector, t, people):
    detector.people = people
    return preview.update(frame(people), t, [['player', *p['box']] for p in people])


class ReacquireTests(unittest.TestCase):
    def start(self, reacquire=True):
        detector = FakePose()
        preview = SelectedPersonPreview(detector, True, None, reacquire=reacquire)
        shooter = person(300)
        step(preview, detector, 0.0, [shooter])
        preview.select(preview.frame_id, 1)
        t = 0.0
        for _ in range(30):                                   # one second of clear tracking: the shirt colour is learned
            t += 1 / 30
            step(preview, detector, t, [person(300 + 30 * t)])
        for _ in range(45):                                   # 1.5 s out of view: the normal 1 s search gives up
            t += 1 / 30
            step(preview, detector, t, [])
        return preview, detector, t

    def test_shooter_who_returns_alone_is_reselected(self):
        preview, detector, t = self.start()
        first = preview.selection_id
        self.assertIsNone(preview.selected)
        self.assertEqual(preview.status, SelectedPersonPreview.DORMANT)
        for _ in range(3):                                    # comes back at the other side of the court; 3 matching frames
            t += 1 / 30
            view = step(preview, detector, t, [person(900)])
        self.assertEqual(view['status'], SelectedPersonPreview.REFOUND)
        self.assertIsNotNone(preview.selected)
        self.assertEqual(preview.selection_id, first + 1)      # a new selection segment, never merged with the old one
        self.assertEqual(preview.reselections, 1)
        t += 1 / 30
        self.assertEqual(step(preview, detector, t, [person(905)])['status'], 'Selected person · live skeleton')

    def test_two_people_with_the_shirt_colour_are_not_guessed(self):
        preview, detector, t = self.start()
        for _ in range(6):
            t += 1 / 30
            step(preview, detector, t, [person(500), person(1000)])
        self.assertIsNone(preview.selected)
        self.assertEqual(preview.status, SelectedPersonPreview.AMBIGUOUS)

    def test_a_different_shirt_is_never_selected(self):
        preview, detector, t = self.start()
        for _ in range(6):
            t += 1 / 30
            step(preview, detector, t, [person(900, shirt=BLUE)])
        self.assertIsNone(preview.selected)
        self.assertEqual(preview.status, SelectedPersonPreview.DORMANT)

    def test_one_or_two_matching_frames_are_not_enough(self):
        preview, detector, t = self.start()
        for _ in range(2):
            t += 1 / 30
            step(preview, detector, t, [person(900)])
        t += 1 / 30
        step(preview, detector, t, [])
        self.assertIsNone(preview.selected)

    def test_live_sessions_are_unchanged(self):
        preview, detector, t = self.start(reacquire=False)
        self.assertIsNone(preview.dormant)
        self.assertEqual(preview.status, SelectedPersonPreview.LOST)
        for _ in range(6):
            t += 1 / 30
            step(preview, detector, t, [person(900)])
        self.assertIsNone(preview.selected)

    def test_selecting_by_hand_cancels_the_search(self):
        preview, detector, t = self.start()
        step(preview, detector, t + 1 / 30, [person(700, shirt=BLUE)])
        preview.select(preview.frame_id, 1)
        self.assertIsNone(preview.dormant)


if __name__ == '__main__':
    unittest.main()
