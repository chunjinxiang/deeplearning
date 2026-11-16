"""The UI-PRMD transfer test's pieces (courtvision/pose/uiprmd.py): conversion, mapping, resampling, enrolment and the subject bootstrap.
No UI-PRMD data needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from courtvision.pose import uiprmd  # noqa: E402


class ConversionTests(unittest.TestCase):
    def test_rotation_matches_the_authors_order(self):
        np.testing.assert_allclose(uiprmd.rotation([0, 0, 90]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)     # Rz alone
        np.testing.assert_allclose(uiprmd.rotation([90, 0, 0]) @ [0, 1, 0], [0, 0, 1], atol=1e-12)     # Rx alone
        r = uiprmd.rotation([30, 40, 50])
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)

    def test_zero_angles_add_offsets_down_each_chain(self):
        positions = np.zeros((1, 22, 3))
        positions[0, 0] = [10, 20, -200]                     # waist, absolute
        positions[0, 1:, 1] = 1.0                            # every other joint 1 cm above its parent
        joints = uiprmd.absolute(positions, np.zeros((1, 22, 3)))[0]
        self.assertAlmostEqual(joints[13, 1], 20 + 6)        # right hand: spine, chest, collar, upper arm, forearm, hand above the waist
        self.assertAlmostEqual(joints[21, 1], 20 + 4)        # right toes: waist > upper leg > lower leg > foot > toes
        self.assertAlmostEqual(joints[5, 1], 20 + 5)         # head tip

    def test_projection_puts_the_subject_upright_in_image_coordinates(self):
        head, foot = np.array([0.0, 50.0, -250.0]), np.array([0.0, -80.0, -250.0])
        image = uiprmd.project(np.stack([head, foot]))
        self.assertLess(image[0, 1], image[1, 1])            # y down: the head is above the foot

    def test_coco_mapping_and_missing_face_joints(self):
        image = np.random.default_rng(0).normal(size=(5, 22, 2))
        coco = uiprmd.to_coco(image)
        self.assertTrue((coco[:, list(uiprmd.NO_KINECT_JOINT), 2] == 0).all())
        np.testing.assert_array_equal(coco[:, 6, :2], image[:, 11])      # right shoulder = Kinect right upper arm (12, 1-based)
        np.testing.assert_array_equal(coco[:, 16, :2], image[:, 20])     # right ankle = Kinect right foot (21)
        self.assertTrue((coco[:, [0, 5, 6, 9, 10, 15, 16], 2] == 1).all())

    def test_resampling_keeps_the_ends_and_gives_48_frames(self):
        keypoints = np.linspace(0, 1, 90)[:, None, None] * np.ones((90, 17, 3))
        out = uiprmd.resample(keypoints)
        self.assertEqual(out.shape, (48, 17, 3))
        self.assertAlmostEqual(out[0, 0, 0], 0.0)
        self.assertAlmostEqual(out[-1, 0, 0], 1.0)


class DesignTests(unittest.TestCase):
    def test_enrolment_is_five_correct_seeded_and_stable(self):
        a = uiprmd.enrolment(7, 3, range(1, 11))
        self.assertEqual(len(a), 5)
        self.assertEqual(a, uiprmd.enrolment(7, 3, range(1, 11)))
        self.assertNotEqual(a, uiprmd.enrolment(8, 3, range(1, 11)))

    def test_enrolled_repetitions_are_never_scored(self):
        rows = np.array([(7, 1, e, c) for c in (1, 0) for e in range(1, 11)] + [(m, s, e, c) for m in uiprmd.MOVEMENTS if m != 7
                         for s in uiprmd.SUBJECTS for e in range(1, 11) for c in (1, 0)] + [(7, s, e, c) for s in uiprmd.SUBJECTS if s != 1
                         for e in range(1, 11) for c in (1, 0)])
        data = np.arange(len(rows), dtype=float)[:, None]
        seen = {}

        def score(queries, refs, subject):
            seen.setdefault(subject, []).append((set(queries[:, 0]), set(refs[:, 0])))
            return queries[:, 0]

        uiprmd.subject_aucs(score, data, rows)
        for calls in seen.values():
            for queries, refs in calls:
                self.assertEqual(len(refs), 5)
                self.assertFalse(queries & refs)
                self.assertEqual(len(queries), 15)

    def test_subject_bootstrap_of_a_constant_is_that_constant(self):
        self.assertEqual(uiprmd.bootstrap([0.7] * 10, resamples=50), [0.7, 0.7])

    def test_groups_and_rule(self):
        self.assertEqual(uiprmd.GROUPS["upper-limb"], (7, 8, 9, 10))
        self.assertEqual(uiprmd.GROUPS["lower-body"], (1, 2, 3, 4, 5, 6))
        self.assertEqual((uiprmd.PRIMARY, uiprmd.BAR), (("V1 upper", "upper-limb"), 0.6))


if __name__ == "__main__":
    unittest.main()
