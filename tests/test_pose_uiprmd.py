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


class RetestTests(unittest.TestCase):
    def test_gate_rule(self):
        self.assertTrue(uiprmd.gate_passes([0.45, 0.58]))        # includes 0.5
        self.assertTrue(uiprmd.gate_passes([0.51, 0.59]))        # upper bound below 0.6
        self.assertFalse(uiprmd.gate_passes([0.52, 0.65]))
        self.assertFalse(uiprmd.gate_passes([0.95, 0.99]))

    def test_canonical_bones_keep_direction_and_take_the_given_length(self):
        rng = np.random.default_rng(0)
        joints = rng.normal(size=(5, 22, 3)) * 10
        lengths = np.r_[0.0, np.arange(1, 22)].astype(float)
        out = uiprmd.canonical(joints, lengths)
        np.testing.assert_allclose(out[:, 0], 0.0)                                   # root at the origin
        got = uiprmd.bone_lengths(out)
        np.testing.assert_allclose(got[:, 1:], np.tile(lengths[1:], (5, 1)), atol=1e-9)
        for joint in (3, 9, 14, 21):
            parent = uiprmd.PARENT[joint]
            a = joints[:, joint - 1] - joints[:, parent - 1]
            b = out[:, joint - 1] - out[:, parent - 1]
            cosine = np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
            np.testing.assert_allclose(cosine, 1.0, atol=1e-9)

    def test_vicon_camera_sees_a_facing_subject_the_right_way_round(self):
        points = np.zeros((4, 39, 3))
        def put(name, xyz):
            points[:, uiprmd.VICON.index(name)] = xyz
        # a subject at the origin facing +y: their left is -x, head 1.6 m up, pelvis 1 m up
        for name, xyz in {"LFHD": (-50, 80, 1650), "RFHD": (50, 80, 1650), "LBHD": (-50, -80, 1650), "RBHD": (50, -80, 1650),
                          "LSHO": (-200, 0, 1400), "RSHO": (200, 0, 1400), "LASI": (-120, 60, 1000), "RASI": (120, 60, 1000),
                          "LPSI": (-60, -80, 1000), "RPSI": (60, -80, 1000)}.items():
            put(name, xyz)
        centre, right, up, forward = uiprmd.vicon_camera({(7, 1, 1, True): points})
        np.testing.assert_allclose(forward, [0, -1, 0], atol=1e-9)                   # the camera stands in front, looking back at them
        left_x = ((points[0, uiprmd.VICON.index("LSHO")] - centre) @ right)
        right_x = ((points[0, uiprmd.VICON.index("RSHO")] - centre) @ right)
        self.assertGreater(left_x, right_x)                                          # their left shoulder on the image's right

    def test_the_scorers_refuse_to_run_when_the_gate_failed(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "retest.json"
            path.write_text(json.dumps({"gate": {"passes": False}}), encoding="utf-8")
            original, uiprmd.RETEST_JSON = uiprmd.RETEST_JSON, path
            try:
                with self.assertRaises(RuntimeError):
                    uiprmd.retest()
            finally:
                uiprmd.RETEST_JSON = original


if __name__ == "__main__":
    unittest.main()
