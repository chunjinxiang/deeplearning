"""Live association helpers (courtvision/pose/live_assoc.py). Saved poses from old own footage (outputs/pose/own_keypoints; reserved clips
excluded) where present, synthetic cases always."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision.pose import live_assoc  # noqa: E402

KEYPOINTS = ROOT / "outputs/pose/own_keypoints"
RESERVED = {"practice_session_02_camera_a_test_375_555_cfr30.mp4", "practice_session_01_camera_a_holdout_1020_1200_cfr30.mp4"}
TWO_PLAYER_SHOT = "trajectory_training_batch_v1_011"            # red shooter moving across; the other player in every frame
JUSTIN_REASONS = [
    "Accepted flight anchor is absent or has competing ball detections.", "Accepted flight observations are too far apart in time.",
    "Competing ball detections make the release chain ambiguous.", "Fewer than two distinct near-hand observations connect to the accepted flight.",
    "Flight motion is implausibly discontinuous.", "No observed release chain across the gap to the accepted flight.",
    "Not enough accepted flight observations close to the estimated release.", "Shooting hand or torso disappeared during the release chain.",
    "Shooting hand or torso is not clear at release.", "The accepted ball track does not clearly separate from the shooting hand.",
    "Tracked ball was not observed near the selected shooting hand.", "More than one selection matches this shot.",
    "No selected person with usable release evidence.", "The full 1.0 s before / 0.3 s after release was not recorded.",
    "Selection changed, pose disappeared, or frames were too sparse across the action.", "Too few confident upper-body and hip observations.",
    "Incomplete normalised pose window."]
RELEASE_REASONS = ["shoulder or wrist not visible", "wrist never above shoulder", "elbow angle unavailable", "no extended elbow before the wrist peak"]


def person(x, y, h=300.0, conf=0.9):
    """A standing person's box and COCO keypoints, torso centred at (x, y) in a 720-high frame."""
    k = np.zeros((17, 3))
    k[:, 2] = conf
    k[0, :2] = (x, y - 0.42 * h)
    for i in range(1, 5):
        k[i, :2] = (x, y - 0.44 * h)
    k[5, :2], k[6, :2] = (x - 0.12 * h, y - 0.3 * h), (x + 0.12 * h, y - 0.3 * h)
    k[7, :2], k[8, :2] = (x - 0.15 * h, y - 0.1 * h), (x + 0.15 * h, y - 0.1 * h)
    k[9, :2], k[10, :2] = (x - 0.15 * h, y + 0.05 * h), (x + 0.15 * h, y + 0.05 * h)
    k[11, :2], k[12, :2] = (x - 0.08 * h, y + 0.05 * h), (x + 0.08 * h, y + 0.05 * h)
    k[13, :2], k[14, :2] = (x - 0.08 * h, y + 0.3 * h), (x + 0.08 * h, y + 0.3 * h)
    k[15, :2], k[16, :2] = (x - 0.08 * h, y + 0.5 * h), (x + 0.08 * h, y + 0.5 * h)
    box = np.array([x - 0.2 * h, y - 0.5 * h, x + 0.2 * h, y + 0.5 * h])
    return box, k


def frame_with(*shirts):
    """A 720x1280 frame with each person's torso painted in a BGR shirt colour: shirts = [((x, y), colour), ...]."""
    image = np.full((720, 1280, 3), 90, np.uint8)
    for (x, y), colour in shirts:
        image[int(y - 0.3 * 300):int(y + 0.05 * 300), int(x - 0.12 * 300):int(x + 0.12 * 300)] = colour
    return image


class ReasonTests(unittest.TestCase):
    def test_every_known_reason_has_plain_text_with_a_hint(self):
        for raw in JUSTIN_REASONS + RELEASE_REASONS:
            plain = live_assoc.plain_reason(raw)
            self.assertNotEqual(plain, raw, raw)
            self.assertRegex(plain, r"[:.] [a-zA-Z]", raw)

    def test_unknown_text_passes_through(self):
        self.assertEqual(live_assoc.plain_reason("something new"), "something new")


class PlausiblePersonTests(unittest.TestCase):
    def test_rejects_small_line_shaped_and_unsure_boxes(self):
        box, k = person(640, 400)
        self.assertEqual(live_assoc.plausible_person(box, k, 720), (True, ""))
        self.assertEqual(live_assoc.plausible_person(box, None, 720), (True, "unverified"))
        self.assertFalse(live_assoc.plausible_person([600, 100, 620, 130], None, 720)[0])          # a light: 30 px high
        self.assertFalse(live_assoc.plausible_person([600, 100, 610, 400], None, 720)[0])          # a court line: 30x taller than wide
        self.assertFalse(live_assoc.plausible_person(box, person(640, 400, conf=0.1)[1], 720)[0])  # no confident joints
        line = [740, 445, 770, 585]                                                                # the red court line's false box
        self.assertEqual(live_assoc.plausible_person(line, None, 720), (True, "unverified"))       # box checks alone pass it
        self.assertEqual(live_assoc.plausible_person(line, None, 720, pose_checked=True), (False, "no body pose"))
        self.assertIn("choose a person", live_assoc.plain_reason("no body pose"))


class TrackerTests(unittest.TestCase):
    RED, BLUE = (40, 40, 200), (200, 60, 30)

    def run_frames(self, tracker, frames):
        return [tracker.update(t, people, image) for t, people, image in frames]

    def test_refinds_the_shooter_by_colour_after_a_short_loss(self):
        tracker = live_assoc.ShooterTracker()
        box, k = person(400, 400)
        tracker.select(box, k, frame_with(((400, 400), self.RED)), 0.0)
        for i in range(1, 6):                                                    # learn the colour while clearly tracked
            tracker.update(i / 30, [(box, k)], frame_with(((400, 400), self.RED)))
        moved_box, moved_k = person(520, 400)                                    # back after 0.4 s, moved (no box overlap)
        states = [tracker.update(0.2 + i / 30, [], frame_with()) for i in range(6)]
        states += [tracker.update(0.6 + i / 30, [(moved_box, moved_k)], frame_with(((520, 400), self.RED))) for i in range(4)]
        self.assertIn("re-finding", [s["state"] for s in states])
        self.assertEqual(states[-1]["state"], "tracking")
        self.assertEqual(len(tracker.refinds), 1)
        np.testing.assert_allclose(tracker.box, moved_box)

    def test_refuses_two_candidates_of_the_same_colour_and_drops_after_one_second(self):
        tracker = live_assoc.ShooterTracker()
        box, k = person(400, 400)
        tracker.select(box, k, frame_with(((400, 400), self.RED)), 0.0)
        a, b = person(500, 400), person(680, 400)                               # separate, both near enough
        states = [tracker.update(0.1 + i / 30, [a, b], frame_with(((500, 400), self.RED), ((680, 400), self.RED))) for i in range(40)]
        self.assertIn("ambiguous", [s["state"] for s in states])
        self.assertEqual(tracker.refinds, [])
        names = [s["state"] for s in states]
        self.assertEqual(names.count("lost"), 1)                                 # dropped once, after 1 s, then idle until reselected
        self.assertEqual(states[-1]["state"], "idle")
        self.assertGreater(states[names.index("lost")]["gap"], 1.0)
        self.assertIsNone(tracker.box)

    def test_an_overlapping_pair_is_not_trusted_until_they_separate(self):
        tracker = live_assoc.ShooterTracker()
        box, k = person(400, 400)
        tracker.select(box, k, frame_with(((400, 400), self.RED)), 0.0)
        close = person(430, 400)                                                 # another player across the shooter
        state = tracker.update(0.1, [(box, k), close], frame_with(((400, 400), self.RED), ((430, 400), self.BLUE)))
        self.assertEqual(state["state"], "re-finding")
        state = tracker.update(0.2, [(box, k), person(800, 400)], frame_with(((400, 400), self.RED), ((800, 400), self.BLUE)))
        self.assertEqual(state["state"], "re-found")

    def test_a_box_without_a_pose_for_over_one_second_is_dropped(self):
        tracker = live_assoc.ShooterTracker()
        line = np.array([740.0, 445.0, 770.0, 585.0])
        tracker.select(line, None, frame_with(), 10.0)
        states = [tracker.update(10.0 + i / 30, [(line, None)], frame_with()) for i in range(1, 40)]
        names = [s["state"] for s in states]
        self.assertEqual(names.count("lost"), 1)
        lost = states[names.index("lost")]
        self.assertEqual(lost["reason"], "pose missing")
        self.assertGreater(lost["gap"], live_assoc.POSE_MISSING_S)
        self.assertEqual(live_assoc.plain_reason(lost["reason"]), "Shooter lost: select again.")

    def test_short_pose_dropouts_keep_the_selection(self):
        tracker = live_assoc.ShooterTracker()
        box, k = person(400, 400)
        tracker.select(box, k, frame_with(((400, 400), self.RED)), 0.0)
        states = [tracker.update(i / 30, [(box, k if i % 20 < 15 else None)], frame_with(((400, 400), self.RED))) for i in range(1, 120)]
        self.assertTrue(all(s["state"] == "tracking" for s in states))     # 5-frame gaps in the pose, every 20 frames

    def test_does_not_take_a_differently_coloured_person(self):
        tracker = live_assoc.ShooterTracker()
        box, k = person(400, 400)
        tracker.select(box, k, frame_with(((400, 400), self.RED)), 0.0)
        other = person(520, 400)
        states = [tracker.update(0.1 + i / 30, [other], frame_with(((520, 400), self.BLUE))) for i in range(10)]
        self.assertTrue(all(s["state"] == "re-finding" for s in states))


def saved_shots(limit=30):
    from courtvision.pose import shot_detect
    index = shot_detect.load_shot_index().set_index("shot_uid")
    out = []
    for path in sorted(KEYPOINTS.glob("*.npz")):
        uid = path.stem
        if uid in index.index and index.loc[uid, "video_id"] not in RESERVED and index.loc[uid, "source"] == "own":
            out.append((uid, index.loc[uid], np.load(path)))
        if len(out) == limit:
            break
    return out


@unittest.skipUnless(KEYPOINTS.is_dir(), "needs the stored own keypoints (not committed)")
class SavedPoseTests(unittest.TestCase):
    def test_plausible_person_keeps_real_shooters(self):
        import cv2
        heights, kept, total = {}, 0, 0
        for uid, row, data in saved_shots(60):
            if row.video_path not in heights:
                capture = cv2.VideoCapture(str(ROOT / row.video_path))
                heights[row.video_path] = capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 2160
                capture.release()
            for box, keypoints in zip(data["boxes"], data["keypoints"]):
                if np.isfinite(box).all():
                    total += 1
                    kept += live_assoc.plausible_person(box, keypoints, heights[row.video_path])[0]
        self.assertGreater(total, 1000)
        self.assertGreaterEqual(kept / total, 0.99)

    def test_pose_release_matches_the_stored_release_and_survives_a_lower_frame_rate(self):
        from courtvision.pose import datasets, release
        checked = 0
        for uid, row, data in saved_shots(30):
            hand = datasets.KNOWN_HAND.get(row.player_id)
            if hand is None:
                continue
            times, frames, keypoints = data["times"], data["frame_indices"], data["keypoints"]
            reference = release.own_shot_release(frames, times, keypoints, row.start_frame, row.end_frame, side=hand)
            if not reference.found:
                continue
            fps = 1 / float(np.median(np.diff(times)))
            start, end = row.start_frame / fps, row.end_frame / fps
            at, why = live_assoc.pose_release_in_window(times, keypoints, start, end, hand)
            self.assertIsNotNone(at, why)
            self.assertLessEqual(abs(at - reference.time) * fps, 3, uid)
            half, _ = live_assoc.pose_release_in_window(times[::2], keypoints[::2], start, end, hand)      # 15 fps
            self.assertIsNotNone(half, uid)
            self.assertLessEqual(abs(half - reference.time) * fps, 3, uid)
            checked += 1
        self.assertGreaterEqual(checked, 10)
        at, why = live_assoc.pose_release_in_window([0.0, 0.1], np.zeros((2, 17, 3)), 0.0, 1.0, "right")
        self.assertIsNone(at)
        self.assertIn(":", why)

    def test_pose_only_association_on_a_saved_shot_and_its_refusal_with_a_second_shooter(self):
        uid, row, data = next((s for s in saved_shots(60) if s[1].player_id == "red"), (None, None, None))
        times, keypoints, boxes = data["times"], data["keypoints"], data["boxes"]
        fps = 1 / float(np.median(np.diff(times)))
        start, end = row.start_frame / fps, row.end_frame / fps
        rows = [{"time": float(t), "selection": 1, "raw": k, "others": []} for t, k in zip(times, keypoints)]
        selection, at, why = live_assoc.pose_only_association(rows, start, end, "right", 2160)
        self.assertEqual(selection, 1, why)
        self.assertTrue(start - 0.6 <= at <= end)
        shifted = [(b + [600, 0, 600, 0], k + [600, 0, 0]) for b, k in zip(boxes, keypoints)]
        rows = [{**r, "others": [s]} for r, s in zip(rows, shifted)]                          # a second person moving the same way
        selection, at, why = live_assoc.pose_only_association(rows, start, end, "right", 2160)
        self.assertIsNone(selection)
        self.assertEqual(why, live_assoc.plain_reason("another person released at the same time"))

    def test_tracker_refinds_the_red_shooter_by_colour_without_taking_the_other_player(self):
        import cv2
        from courtvision.pose import shot_detect
        path = KEYPOINTS / f"{TWO_PLAYER_SHOT}.npz"
        row = shot_detect.load_shot_index().set_index("shot_uid").loc[TWO_PLAYER_SHOT]
        video = ROOT / row.video_path
        if not path.is_file() or not video.is_file():
            self.skipTest("needs the two-player clip and its stored keypoints")
        data, n = np.load(path), 60
        wanted = [int(f) for f in data["frame_indices"][:n]]
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
        frames = {}
        for index in range(wanted[0], wanted[-1] + 1):
            ok, image = capture.read()
            if not ok:
                break
            frames[index] = image
        capture.release()
        tracker = live_assoc.ShooterTracker()
        tracker.select(data["boxes"][0], data["keypoints"][0], frames[wanted[0]], float(data["times"][0]))
        took_other = False
        for i in range(1, n):
            people = [(data["runner_up_boxes"][i], data["runner_up_keypoints"][i])]
            if not 1 <= i < 23:                                  # the shooter is missing for 0.73 s while moving off their old box
                people.append((data["boxes"][i], data["keypoints"][i]))
            state = tracker.update(float(data["times"][i]), people, frames[wanted[i]])
            took_other |= state["box"] is not None and np.allclose(state["box"], data["runner_up_boxes"][i])
        self.assertFalse(took_other)
        self.assertEqual([r["method"] for r in tracker.refinds], ["colour"])
        np.testing.assert_allclose(tracker.box, data["boxes"][n - 1])

if __name__ == "__main__":
    unittest.main()
