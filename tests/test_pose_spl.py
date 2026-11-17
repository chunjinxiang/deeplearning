"""SPL loader checks on tiny synthetic trial files; no raw data needed."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from courtvision.pose import spl

ROOT = Path(__file__).resolve().parents[1]
REAL_TRIAL = ROOT / "data/raw/spl_pose/2025-12-18/P0002/BB_FT_P0002_T0001.json"
STANDARD_COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def position(frame, joint):
    # Unique, recognisable value per frame and joint.
    return [frame * 1000 + joint, frame * 1000 + joint + 0.25, frame * 1000 + joint + 0.5]


def trial_json(session="2025-12-18", participant="P0002", trial_id="T0001", fps=60, n=5,
               seconds_time=False):
    tracking = []
    for frame in range(n):
        time = frame / fps if seconds_time else math.floor(frame * 1000 / fps)
        player = {name: position(frame, j) for j, name in enumerate(spl.SPL_JOINTS)}
        tracking.append({"frame": frame, "time": time,
                         "data": {"ball": [1.0 + frame, 2.0, 3.0], "player": player}})
    tracking[1]["data"]["player"]["LEFT_WRIST"] = [None, None, None]   # missing COCO joint
    tracking[2]["data"]["player"]["LEFT_FIRST_FINGER_CMC"] = [None, None, None]  # non-COCO
    tracking[3]["data"]["ball"] = [float("nan")] * 3
    return {"sampling_rate": fps, "trial_date": session, "participant_id": participant,
            "trial_id": trial_id, "result": "made", "landing_x": 1.5, "landing_y": 10.25,
            "entry_angle": 44.0, "tracking": tracking}


class SPLLoaderTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def write(self, data, name="BB_FT_P0002_T0001.json", subfolder="2025-12-18/P0002"):
        path = self.root / subfolder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")  # NaN written as in SPL files
        return path

    def test_shapes_and_fields(self):
        trial = spl.load_trial(self.write(trial_json()))
        self.assertEqual(len(spl.SPL_JOINTS), 69)
        self.assertEqual(len(set(spl.SPL_JOINTS)), 69)
        self.assertEqual(trial.joints.shape, (5, 69, 3))
        self.assertEqual(trial.ball.shape, (5, 3))
        self.assertEqual(trial.coco17().shape, (5, 17, 3))
        self.assertEqual(trial.n_frames, 5)
        self.assertEqual((trial.participant, trial.session, trial.trial_id, trial.sampling_rate),
                         ("P0002", "2025-12-18", "T0001", 60))
        self.assertEqual((trial.result, trial.entry_angle, trial.landing_x, trial.landing_y),
                         ("made", 44.0, 1.5, 10.25))

    def test_time_is_converted_from_milliseconds(self):
        for fps in (30, 60):
            trial = spl.load_trial(self.write(trial_json(fps=fps, n=61)))
            np.testing.assert_allclose(trial.times, np.arange(61) / fps, atol=0.001)
            self.assertEqual(trial.times[1], math.floor(1000 / fps) / 1000)

    def test_seconds_or_gaps_in_time_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not milliseconds"):
            spl.load_trial(self.write(trial_json(seconds_time=True)))
        data = trial_json()
        del data["tracking"][2]
        with self.assertRaisesRegex(ValueError, "missing or out of order"):
            spl.load_trial(self.write(data))

    def test_missing_values_stay_nan_and_nothing_else_changes(self):
        data = trial_json()
        del data["tracking"][4]["data"]["player"]["NECK"]  # absent key
        trial = spl.load_trial(self.write(data))
        wrist = spl.SPL_JOINTS.index("LEFT_WRIST")
        cmc = spl.SPL_JOINTS.index("LEFT_FIRST_FINGER_CMC")
        neck = spl.SPL_JOINTS.index("NECK")
        self.assertTrue(np.isnan(trial.joints[1, wrist]).all())
        self.assertTrue(np.isnan(trial.joints[2, cmc]).all())
        self.assertTrue(np.isnan(trial.joints[4, neck]).all())
        self.assertTrue(np.isnan(trial.ball[3]).all())
        self.assertEqual(int(np.isnan(trial.joints).any(axis=2).sum()), 3)
        self.assertEqual(int(np.isnan(trial.ball).any(axis=1).sum()), 1)
        np.testing.assert_array_equal(trial.joints[0, wrist], position(0, wrist))
        np.testing.assert_array_equal(trial.ball[4], [5.0, 2.0, 3.0])

    def test_coco17_order_and_mapping(self):
        self.assertEqual(list(spl.COCO17), STANDARD_COCO17)
        self.assertEqual(list(spl.COCO17_TO_SPL), STANDARD_COCO17)
        self.assertTrue(set(spl.COCO17_TO_SPL.values()) <= set(spl.SPL_JOINTS))
        trial = spl.load_trial(self.write(trial_json()))
        selected = trial.coco17()
        for k, name in enumerate(spl.COCO17):
            j = spl.SPL_JOINTS.index(name.upper())
            np.testing.assert_array_equal(selected[0, k], position(0, j))

    def test_unknown_joint_is_rejected(self):
        data = trial_json()
        data["tracking"][0]["data"]["player"]["LEFT_ELBOW_TYPO"] = [0.0, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "unknown joint"):
            spl.load_trial(self.write(data))

    def test_trial_table(self):
        self.write(trial_json(trial_id="T0002"), name="BB_FT_P0002_T0002.json")
        self.write(trial_json())
        self.write(trial_json(session="2024-08-28", participant="P0001", fps=30, n=4),
                   name="BB_FT_P0001_T0001.json", subfolder="2024-08-28/P0001")
        table = spl.load_trial_table(self.root)
        self.assertEqual(list(table.columns), [
            "path", "session", "participant", "trial_id", "result", "entry_angle", "landing_x",
            "landing_y", "fps", "n_frames", "duration_s", "coco17_complete_fraction",
            "ball_valid_frames"])
        self.assertEqual(len(table), 3)
        self.assertEqual(list(table.trial_id), ["T0001", "T0001", "T0002"])
        first, second = table.iloc[0], table.iloc[1]
        self.assertEqual((first.session, first.fps, first.n_frames), ("2024-08-28", 30, 4))
        self.assertAlmostEqual(first.duration_s, 0.1)  # floor(3 * 1000 / 30) ms
        self.assertAlmostEqual(second.duration_s, 0.066)  # floor(4 * 1000 / 60) ms
        self.assertAlmostEqual(second.coco17_complete_fraction, 4 / 5)  # frame 1 lacks a wrist
        self.assertEqual(second.ball_valid_frames, 4)
        self.assertEqual(second.path, "2025-12-18/P0002/BB_FT_P0002_T0001.json")

    def test_empty_root_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            spl.load_trial_table(self.root)

    def test_joint_order_matches_a_real_file_when_downloaded(self):
        if not REAL_TRIAL.exists():
            self.skipTest("SPL data not downloaded; run scripts/fetch_spl_data.py.")
        raw = json.loads(REAL_TRIAL.read_text(encoding="utf-8"))
        self.assertEqual(tuple(raw["tracking"][0]["data"]["player"]), spl.SPL_JOINTS)
        trial = spl.load_trial(REAL_TRIAL)
        self.assertEqual(trial.joints.shape, (240, 69, 3))
        self.assertEqual(trial.sampling_rate, 60)


if __name__ == "__main__":
    unittest.main()
