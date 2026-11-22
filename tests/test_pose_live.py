"""Live pose engine on synthetic keypoint streams (no camera, no YOLO)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from app.pose import engine
from courtvision.pose import baselines, dense, live, preprocess

FPS = 30.0


def person(cx, cy, size, u_shoot=0.0, elbow_shoot=90.0, u_guide=0.0, elbow_guide=90.0):
    """Keypoints [17, 3] in pixels (y down) of a standing person whose right (shooting) and left arms are
    raised by u (0 = hanging, 1 = straight up) with the given elbow angles."""
    k = np.zeros((17, 3))
    k[:, 2] = 1.0
    k[0, :2] = (cx, cy - 0.45 * size)
    k[1, :2], k[2, :2] = (cx - 0.02 * size, cy - 0.47 * size), (cx + 0.02 * size, cy - 0.47 * size)
    k[3, :2], k[4, :2] = (cx - 0.04 * size, cy - 0.46 * size), (cx + 0.04 * size, cy - 0.46 * size)
    k[5, :2], k[6, :2] = (cx - 0.1 * size, cy - 0.3 * size), (cx + 0.1 * size, cy - 0.3 * size)
    k[11, :2], k[12, :2] = (cx - 0.06 * size, cy), (cx + 0.06 * size, cy)
    k[13, :2], k[14, :2] = (cx - 0.06 * size, cy + 0.25 * size), (cx + 0.06 * size, cy + 0.25 * size)
    k[15, :2], k[16, :2] = (cx - 0.06 * size, cy + 0.5 * size), (cx + 0.06 * size, cy + 0.5 * size)
    for shoulder, elbow, wrist, sign, u, angle in ((6, 8, 10, 1, u_shoot, elbow_shoot), (5, 7, 9, -1, u_guide, elbow_guide)):
        theta = np.pi * u                                            # upper arm: 0 = down, pi = straight up
        upper = np.array([sign * np.sin(theta), np.cos(theta)])
        phi = sign * (np.pi - np.radians(angle))                     # forearm bends by 180 - elbow angle
        forearm = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]) @ upper
        k[elbow, :2] = k[shoulder, :2] + 0.17 * size * upper
        k[wrist, :2] = k[elbow, :2] + 0.15 * size * forearm
    return k


def box(cx, cy, size):
    return np.array([cx - 0.3 * size, cy - 0.55 * size, cx + 0.3 * size, cy + 0.55 * size])


def shot_motion(extend=True, peak_elbow=175.0):
    """Per-frame (u, elbow) of one shot: idle 1 s, rise 0.8 s, hold 0.3 s, lower 0.6 s, idle 1 s."""
    frames = []
    for t in np.arange(0, 1.0, 1 / FPS):
        frames.append((0.0, 90.0))
    for t in np.arange(0, 0.8, 1 / FPS):
        u = t / 0.8
        frames.append((u, 90.0 + (peak_elbow - 90.0) * min(1.0, u / 0.85) if extend else 90.0))
    frames += [(1.0, peak_elbow if extend else 90.0)] * int(0.3 * FPS)
    for t in np.arange(0, 0.6, 1 / FPS):
        u = 1 - t / 0.6
        frames.append((u, 90.0 + ((peak_elbow if extend else 90.0) - 90.0) * u))
    frames += [(0.0, 90.0)] * int(1.0 * FPS)
    return frames


def stream(shots=3, extend=True, cx=640.0, cy=400.0, size=400.0, start=0.0, peak_elbows=None):
    """(times, boxes, keypoints) of one person shooting ``shots`` times."""
    times, keypoints = [], []
    for s in range(shots):
        peak = peak_elbows[s] if peak_elbows else 175.0
        for u, elbow in shot_motion(extend, peak):
            keypoints.append(person(cx, cy, size, u, elbow, 0.8 * u, 100.0))
    times = start + np.arange(len(keypoints)) / FPS
    return times, np.array([box(cx, cy, size)] * len(keypoints)), np.array(keypoints)


PROFILE_FOLDERS = []


def new_engine(**kwargs):
    """An engine with its own empty profile folder (never the real outputs/pose/profiles)."""
    folder = tempfile.TemporaryDirectory()
    PROFILE_FOLDERS.append(folder)
    kwargs.setdefault("store", engine.ProfileStore(folder.name))
    return engine.Engine(**kwargs)


def tearDownModule():
    for folder in PROFILE_FOLDERS:
        folder.cleanup()


def run(eng, times, boxes, keypoints):
    events = []
    for t, b, k in zip(times, boxes, keypoints):
        events += eng.update(t, b[None], k[None]).events
    return events


def tiny_b2():
    """A small B2 fitted on synthetic normalised windows (the live tests do not need the SPL data)."""
    rng = np.random.default_rng(0)
    windows = []
    for i in range(30):
        times, boxes, keypoints = stream(1, peak_elbows=[165 + rng.uniform(0, 14)])
        keypoints = keypoints + rng.normal(0, 1.5, keypoints.shape) * [1, 1, 0]
        window, _ = live.shot_window(times, keypoints, 1.55, "right")
        windows.append(window)
    return baselines.PCAMahalanobis(components=5).fit(np.array(windows), pd.DataFrame(index=range(30)))


class ReleaseTests(unittest.TestCase):
    def test_one_release_per_shot(self):
        eng = new_engine()
        times, boxes, keypoints = stream(3)
        releases = [e for e in run(eng, times, boxes, keypoints) if e["type"] == "release"]
        self.assertEqual(len(releases), 3)
        shot_length = len(shot_motion()) / FPS
        for i, event in enumerate(releases):
            self.assertAlmostEqual(event["time"] - i * shot_length, 1.0 + 0.56, delta=0.2)   # around u = 0.7
            self.assertEqual(event["side"], "right")
            self.assertGreaterEqual(event["elbow"], engine.MIN_ELBOW_DEG)

    def test_no_release_for_a_raised_arm_without_extension(self):
        eng = new_engine()
        times, boxes, keypoints = stream(2, extend=False)
        self.assertFalse([e for e in run(eng, times, boxes, keypoints) if e["type"] == "release"])

    def test_release_waits_for_the_window_to_complete(self):
        eng = new_engine()
        times, boxes, keypoints = stream(1)
        for t, b, k in zip(times, boxes, keypoints):
            for event in eng.update(t, b[None], k[None]).events:
                if event["type"] == "release":
                    self.assertGreaterEqual(t, event["time"] + engine.WINDOW_AFTER_S + engine.CONFIRM_S)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b2 = tiny_b2()

    def test_scoring_matches_the_offline_code(self):
        rng = np.random.default_rng(1)
        references = []
        for i in range(5):
            times, boxes, keypoints = stream(1, peak_elbows=[168 + 2 * i])
            references.append(live.shot_window(times, keypoints, 1.55, "right")[0])
        eng = new_engine(b2=self.b2)
        eng.set_profile(engine.Profile("tester", "right", np.array(references)))
        times, boxes, keypoints = stream(2, peak_elbows=[172, 160])
        keypoints = keypoints + rng.normal(0, 1.0, keypoints.shape) * [1, 1, 0]
        events = run(eng, times, boxes, keypoints)
        scored = [e for e in events if e["type"] == "shot_scored"]
        releases = [e for e in events if e["type"] == "release"]
        self.assertEqual(len(scored), 2)
        last = releases[-1]["time"]
        offline_raw = preprocess.window(times, keypoints, last)                  # offline path, whole stream
        offline, _ = preprocess.normalise_2d(offline_raw, "right")
        expected = self.b2.score(offline[None], np.array(references))[0]
        self.assertAlmostEqual(scored[-1]["distance"], float(expected), places=6)
        expected_map = dense.raw_scorer("knn").deviation_map(offline[None], np.array(references))[0]
        np.testing.assert_allclose(eng.card["map"], expected_map, atol=1e-9)
        self.assertTrue(0 <= scored[-1]["score"] <= 100)
        self.assertEqual(set(scored[-1]["phases"]), set(live.PHASES))
        self.assertTrue(scored[-1]["sentence"].split(":")[0].lower() in live.PHASES)

    def test_no_profile_gives_an_unscored_shot(self):
        eng = new_engine(b2=self.b2)
        times, boxes, keypoints = stream(1)
        events = run(eng, times, boxes, keypoints)
        self.assertEqual([e["type"] for e in events if e["type"] != "release"], ["shot_unscored"])


class CalibrationTests(unittest.TestCase):
    def samples(self):
        rows = []
        for player, shift in (("A", 0.9), ("B", 1.0), ("C", 1.1)):
            for i in range(20):
                base = {"player": player, "fault": "clean", "level": 0}
                rows.append({**base, "relative_distance": shift + 0.01 * i, **{p: shift for p in live.PHASES}})
                rows.append({"player": player, "fault": "elbow_flare", "level": 2, "relative_distance": 2 * shift + 0.01 * i,
                             **{p: 2 * shift for p in live.PHASES}})
                rows.append({"player": player, "fault": "short_follow_through", "level": 2,
                             "relative_distance": 2 * shift, **{p: 3 * shift for p in live.PHASES}})
        return pd.DataFrame(rows)

    def test_anchors_are_reproduced_and_the_score_falls_with_distance(self):
        mapping = live.anchored_mapping(1.0, 1.6)
        self.assertAlmostEqual(live.calibrated(1.0, mapping), 80.0)
        self.assertAlmostEqual(live.calibrated(1.6, mapping), 40.0)
        scores = [live.calibrated(r, mapping) for r in (0.5, 1.0, 2.0, 4.0)]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 < s < 100 for s in scores))

    def test_fit_uses_each_player_equally_and_only_active_faults_for_a_phase(self):
        mapping = live.fit_mapping(self.samples())
        overall = mapping["overall"]
        self.assertAlmostEqual(overall["clean_value"], np.mean([0.9, 1.0, 1.1]) + 0.095, places=6)
        self.assertAlmostEqual(live.calibrated(overall["clean_value"], (overall["slope"], overall["midpoint"])), 80.0)
        self.assertAlmostEqual(mapping["phases"]["set"]["fault_value"], 2.0)      # elbow flare, not follow-through
        self.assertAlmostEqual(mapping["phases"]["follow-through"]["fault_value"], 3.0)   # and the other way round

    def test_fallback_when_the_file_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(live.load_score_calibration(Path(folder) / "none.json"))
        references = np.array([live.shot_window(*stream(1, peak_elbows=[170 + i])[::2], 1.55, "right")[0] for i in range(5)])
        scorer = live.FormScorer(references, tiny_b2(), calibration=None)
        card = scorer.score(references[0])
        self.assertEqual(card["score_method"], "percentile")
        self.assertEqual(card["score"], card["percentile_score"])

    def test_the_saved_mapping_is_used(self):
        references = np.array([live.shot_window(*stream(1, peak_elbows=[170 + i])[::2], 1.55, "right")[0] for i in range(5)])
        entry = {"slope": 4.0, "midpoint": 0.2}
        scorer = live.FormScorer(references, tiny_b2(), calibration={"overall": entry, "phases": {p: entry for p in live.PHASES}})
        card = scorer.score(references[0])
        self.assertEqual(card["score_method"], "calibrated")
        self.assertAlmostEqual(card["score"], live.calibrated(card["relative_distance"], (4.0, 0.2)))


class NormalisationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b2 = tiny_b2()
        cls.references = np.array([live.shot_window(*stream(1, peak_elbows=[165 + 2 * i])[::2], 1.55, "right")[0]
                                   for i in range(6)])
        median, spread = {"slope": 4.0, "midpoint": 0.2, "spread_c": 0}, {"slope": 3.0, "midpoint": 0.1, "spread_c": 2}
        cls.calibration = {"overall": median, "norms": {"median": median, "spread": spread},
                           "phases": {p: median for p in live.PHASES}}

    def test_normalisation_is_the_median_and_a_floored_mad(self):
        stats = live.profile_normalisation([1.0, 2.0, 3.0, 10.0])
        self.assertEqual((stats["median"], stats["mad"], stats["shots"]), (2.5, 1.0, 4))
        self.assertAlmostEqual(live.profile_normalisation([2.0, 2.0, 2.0])["mad"], 0.02)
        self.assertAlmostEqual(live.denominator(stats, 2), 2.5 + 2 * live.ROBUST_SD)

    def test_median_mode_is_the_earlier_score(self):
        scorer = live.FormScorer(self.references, self.b2, calibration=self.calibration, norm="median")
        card = scorer.score(self.references[0])
        self.assertEqual(card["score_norm"], "median")
        self.assertEqual(card["normalised_distance"], card["relative_distance"])
        self.assertAlmostEqual(card["score"], live.calibrated(card["relative_distance"], (4.0, 0.2)))

    def test_spread_mode_divides_by_median_plus_spread_and_keeps_the_relative_distance(self):
        scorer = live.FormScorer(self.references, self.b2, calibration=self.calibration)
        card = scorer.score(self.references[0])
        stats = live.profile_normalisation(scorer.loo_distances)
        self.assertEqual(card["score_norm"], "spread")
        self.assertAlmostEqual(card["normalised_distance"], card["distance"] / live.denominator(stats, 2))
        self.assertAlmostEqual(card["relative_distance"], card["distance"] / stats["median"])     # identity's measure
        self.assertAlmostEqual(card["score"], live.calibrated(card["normalised_distance"], (3.0, 0.1)))

    def test_stored_normalisation_is_used_and_an_old_calibration_falls_back_to_the_median(self):
        stored = {"median": 2.0, "mad": 0.5, "shots": 6}
        scorer = live.FormScorer(self.references, self.b2, calibration=self.calibration, normalisation=stored)
        self.assertAlmostEqual(scorer.divisor, 2.0 + 2 * live.ROBUST_SD * 0.5)
        old = {"overall": self.calibration["overall"], "phases": self.calibration["phases"]}
        self.assertEqual(live.FormScorer(self.references, self.b2, calibration=old).norm, "median")

    def test_a_high_score_reads_close_to_your_usual_shots(self):
        low = {"slope": 4.0, "midpoint": -9.0, "spread_c": 0}                   # every distance scores near 0
        high = {"slope": 4.0, "midpoint": 9.0, "spread_c": 0}                   # every distance scores near 100
        query = self.references[0] + 0.5
        cards = {}
        for name, entry in (("low", low), ("high", high)):
            calibration = {"overall": entry, "phases": {p: entry for p in live.PHASES}}
            cards[name] = live.FormScorer(self.references, self.b2, calibration=calibration).score(query)
        self.assertGreaterEqual(cards["high"]["top"]["z"], live.QUIET_Z)
        self.assertNotIn("close to your usual shots", cards["low"]["sentence"])
        # A high score never reads as a deviation. Here the six near-identical synthetic references make the load phase score about 0
        # under this calibration, so the sentence names that phase instead of saying "close" (live.feedback_sentence).
        self.assertLess(cards["high"]["phases"]["load"], live.PHASE_LOW)
        self.assertTrue(cards["high"]["sentence"].startswith("Load: further from your usual shots than the other phases ("))
        self.assertEqual(cards["low"]["top"], cards["high"]["top"])

    def test_an_unknown_norm_is_refused(self):
        with self.assertRaises(ValueError):
            live.FormScorer(self.references, self.b2, calibration=None, norm="absolute")

    def test_the_spread_rule_takes_the_largest_passing_c(self):
        good = {"clean": 80.0, "medium": 45.0, "enrolment_sd": 5.0}
        self.assertEqual(live.choose_spread({0: good, 1: good, 2: {**good, "enrolment_sd": 9.0}}), 1)
        self.assertEqual(live.choose_spread({0: good, 1: {**good, "clean": 84.0}, 2: {**good, "medium": 60.0}}), 0)
        self.assertEqual(live.choose_spread({0: {**good, "enrolment_sd": 9.0}}), 0)

    def test_spot_distance_is_to_the_third_nearest_enrolment_shot(self):
        spots = [[0.1, 0.0], [0.1, 0.0], [0.5, 0.0], [0.9, 0.0]]
        self.assertAlmostEqual(live.spot_distance([0.1, 0.0], spots), 0.4)
        self.assertAlmostEqual(live.spot_distance([0.1, 0.0], spots[:2]), 0.0)     # fewer shots than the neighbour
        spot = live.shot_spot(np.tile([960.0, 540.0, 1.0], (17, 1)), [0, 0, 100, 540], (1920, 1080))
        self.assertAlmostEqual(spot[0], 0.5)
        self.assertAlmostEqual(spot[1], 0.5 * np.log(0.5))


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b2 = tiny_b2()

    def test_enrolment_saves_normalisation_and_spots_and_logs_the_spot_distance(self):
        with tempfile.TemporaryDirectory() as folder:
            eng = new_engine(b2=self.b2, store=engine.ProfileStore(folder))
            eng.frame_size = (1920, 1080)
            eng.start_enrolment("Cy", "right", shots=3)
            times, boxes, keypoints = stream(3, peak_elbows=[168, 171, 174])
            run(eng, times, boxes, keypoints)
            while eng.review():
                eng.answer_review(True)
            profile = engine.ProfileStore(folder).load("Cy")
            self.assertEqual(profile.normalisation["shots"], 3)
            self.assertEqual(len(profile.spots), 3)
            scorer = eng.profile_scorer(profile)
            self.assertAlmostEqual(scorer.normalisation["median"], profile.normalisation["median"])
            near = run(eng, times[:len(shot_motion())] + 10, boxes[:len(shot_motion())], keypoints[:len(shot_motion())])
            close = [e for e in near if e["type"] == "shot_scored"][0]["spot_distance"]
            eng.set_profile(engine.Profile("Cy", "right", profile.references, spots=[[0.99, 0.0]] * 3))
            far = run(eng, times[:len(shot_motion())] + 20, boxes[:len(shot_motion())], keypoints[:len(shot_motion())])
            self.assertGreater([e for e in far if e["type"] == "shot_scored"][0]["spot_distance"], close)

    def test_an_old_profile_loads_and_skips_the_spot_check(self):
        with tempfile.TemporaryDirectory() as folder:
            store = engine.ProfileStore(folder)
            references = np.array([live.shot_window(*stream(1, peak_elbows=[170 + i])[::2], 1.55, "right")[0] for i in range(4)])
            store.save(engine.Profile("Old", "right", references))
            info = Path(folder) / "Old.json"
            text = json.loads(info.read_text(encoding="utf-8"))
            del text["normalisation"], text["spots"]
            info.write_text(json.dumps(text), encoding="utf-8")
            profile = store.load("Old")
            self.assertIsNone(profile.normalisation)
            eng = new_engine(b2=self.b2, store=store)
            eng.frame_size = (1920, 1080)
            times, boxes, keypoints = stream(1)
            card = [e for e in run(eng, times, boxes, keypoints) if e["type"] == "shot_scored"][0]
            self.assertNotIn("spot_distance", card)

    def test_enrolment_saves_and_reloads_a_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            store = engine.ProfileStore(folder)
            eng = new_engine(b2=self.b2, store=store)
            eng.start_enrolment("Ann Lee", "right", shots=3)
            events = []
            shot = len(shot_motion())
            times, boxes, keypoints = stream(5, peak_elbows=[168, 171, 174, 170, 172])
            for i in range(5):                                                 # accept all but the second shot
                part = slice(i * shot, (i + 1) * shot)
                events += run(eng, times[part], boxes[part], keypoints[part])
                while eng.review():
                    events += eng.answer_review(i != 1)
            decisions = [(e["number"], e["decision"]) for e in events if e["type"] == "enrolment_progress"]
            self.assertEqual(decisions, [(1, "accepted"), (2, "rejected"), (3, "accepted"), (4, "accepted")])
            self.assertEqual([e["type"] for e in events].count("profile_saved"), 1)
            self.assertEqual([e for e in events if e["type"] == "shot_scored"][0]["player"], "Ann Lee")
            reloaded = engine.ProfileStore(folder).load("Ann Lee")
            np.testing.assert_allclose(reloaded.references, eng.profiles["Ann Lee"].references, atol=1e-6)
            self.assertEqual(len(reloaded.references), 3)
            self.assertEqual(reloaded.hand, "right")
            self.assertEqual([s["decision"] for s in reloaded.review["shots"]],
                             ["accepted", "rejected", "accepted", "accepted"])
            self.assertEqual(reloaded.review["rule"], live.OUTLIER_RULE)
            self.assertIsNotNone(reloaded.review["shots"][0]["loo_distance"])
            self.assertTrue((Path(folder) / "Ann_Lee.json").is_file())
            again = new_engine(b2=self.b2, store=engine.ProfileStore(folder))           # a new session loads it
            self.assertEqual(again.profile.name, "Ann Lee")

    def test_shots_wait_in_a_queue_while_the_video_runs(self):
        eng = new_engine(b2=self.b2)
        eng.start_enrolment("Bo", "right", shots=2)
        times, boxes, keypoints = stream(3, peak_elbows=[168, 171, 174])
        events = run(eng, times, boxes, keypoints)
        self.assertEqual([e["queued"] for e in events if e["type"] == "enrolment_candidate"], [1, 2, 3])
        self.assertEqual(eng.overlay()["review"]["kind"], "candidate")
        self.assertEqual(eng.overlay()["review"]["number"], 1)
        eng.answer_review(True)
        saved = eng.answer_review(True)
        self.assertEqual(saved[-1]["type"], "profile_saved")
        self.assertIsNone(eng.enrolment)
        self.assertEqual(eng.profiles["Bo"].review["shots"][2]["decision"], "not needed")

    def enrol_with_outlier(self, eng, shots=6):
        """Accepted windows where shot 3 is planted far from the others."""
        rng = np.random.default_rng(0)
        eng.start_enrolment("Cy", "right", shots=shots)
        enrolment = eng.enrolment
        base = stream(1)
        for i in range(shots):
            keypoints = base[2] + rng.normal(0, 1.0, base[2].shape) * [1, 1, 0]
            if i == 2:
                keypoints = keypoints + [120.0, 0.0, 0.0] * (np.arange(17) % 2)[:, None]
            window, reason = live.shot_window(base[0], keypoints, 1.55, "right")
            eng.enrol(window, reason, {"time": 1.55 + i})
        return enrolment

    def test_outlier_is_flagged_and_can_be_dropped(self):
        eng = new_engine(b2=self.b2)
        self.enrol_with_outlier(eng)
        events = []
        for _ in range(6):
            events += eng.answer_review(True)
        flagged = [e for e in events if e["type"] == "enrolment_outliers"]
        self.assertEqual(flagged[0]["numbers"], [3])
        self.assertEqual(eng.overlay()["review"]["kind"], "outlier")
        self.assertGreater(eng.overlay()["review"]["distance"], eng.overlay()["review"]["limit"])
        events = eng.answer_review(False)
        self.assertEqual(events[-1]["type"], "profile_saved")
        self.assertEqual(events[-1]["references"], 5)
        record = eng.profiles["Cy"].review["shots"][2]
        self.assertEqual((record["flagged"], record["outlier_decision"]), (True, "dropped"))

    def test_outlier_can_be_kept(self):
        eng = new_engine(b2=self.b2)
        self.enrol_with_outlier(eng)
        for _ in range(6):
            eng.answer_review(True)
        self.assertEqual(eng.answer_review(True)[-1]["references"], 6)
        self.assertEqual(eng.profiles["Cy"].review["shots"][2]["outlier_decision"], "kept")

    def test_dropping_below_the_minimum_collects_more_shots(self):
        eng = new_engine(b2=self.b2)
        enrolment = self.enrol_with_outlier(eng, shots=5)
        for _ in range(5):
            eng.answer_review(True)
        self.assertEqual(eng.overlay()["review"]["kind"], "outlier")
        events = eng.answer_review(False)
        self.assertEqual(events[-1]["decision"], "more shots needed")
        self.assertEqual(enrolment["stage"], "collect")
        self.assertEqual(eng.overlay()["player"], "enrolling Cy (4/5)")
        times, boxes, keypoints = stream(1)
        run(eng, times, boxes, keypoints)
        events = []
        while eng.review():                                                    # the new shot may be flagged in turn
            events += eng.answer_review(True)
        self.assertEqual(events[-1]["type"], "profile_saved")
        self.assertEqual(events[-1]["references"], 5)

    def two_profiles(self, threshold=100.0):
        straight = [live.shot_window(*stream(1, peak_elbows=[170 + i])[::2], 1.55, "right")[0] for i in range(5)]
        bent = []
        for i in range(5):
            times, boxes, keypoints = stream(1, size=300, peak_elbows=[150 + i])
            bent.append(live.shot_window(times, keypoints, 1.5, "right")[0])
        eng = new_engine(b2=self.b2, identity_threshold=threshold)
        eng.profiles = {"straight": engine.Profile("straight", "right", np.array(straight)),
                        "bent": engine.Profile("bent", "right", np.array(bent))}
        return eng

    def test_identity_is_only_a_suggestion(self):
        eng = self.two_profiles()
        eng.set_profile(eng.profiles["bent"])
        times, boxes, keypoints = stream(1, peak_elbows=[172])
        events = run(eng, times, boxes, keypoints)
        scored = [e for e in events if e["type"] == "shot_scored"]
        self.assertEqual(scored[0]["player"], "bent")                          # scored against the active profile
        suggestion = [e for e in events if e["type"] == "identity_suggestion"][0]
        self.assertEqual((suggestion["kind"], suggestion["name"]), ("match", "straight"))
        self.assertIn("Looks like straight (", suggestion["text"])
        self.assertEqual(eng.profile.name, "bent")                             # never switched automatically
        self.assertEqual(eng.overlay()["suggestion"]["name"], "straight")
        self.assertEqual(eng.accept_suggestion()["name"], "straight")
        self.assertEqual(eng.profile.name, "straight")
        self.assertIsNone(eng.overlay()["suggestion"])
        self.assertIsNone(eng.accept_suggestion())

    def test_no_suggestion_when_the_active_profile_is_the_nearest(self):
        eng = self.two_profiles()
        eng.set_profile(eng.profiles["straight"])
        times, boxes, keypoints = stream(1, peak_elbows=[172])
        self.assertNotIn("identity_suggestion", [e["type"] for e in run(eng, times, boxes, keypoints)])

    def test_unknown_player_and_no_active_profile(self):
        eng = self.two_profiles(threshold=1e-6)                                # nobody is close enough
        times, boxes, keypoints = stream(1, peak_elbows=[172])
        events = run(eng, times, boxes, keypoints)
        self.assertEqual([e["type"] for e in events if e["type"] != "release"], ["shot_unscored", "identity_suggestion"])
        self.assertEqual(eng.overlay()["suggestion"]["text"], "Unknown player - enrol?")
        self.assertIsNone(eng.accept_suggestion())
        self.assertIsNone(eng.profile)

    def test_switching_profiles_by_hand(self):
        eng = self.two_profiles()
        self.assertEqual([eng.cycle_profile() for _ in range(3)], ["bent", "straight", "bent"])

    def test_confidence_is_the_share_of_unenrolled_shots_further_away(self):
        block = {"impostor_percentiles": np.linspace(1.0, 3.0, 51).tolist()}
        self.assertAlmostEqual(live.identity_confidence(0.5, block), 1.0)
        self.assertAlmostEqual(live.identity_confidence(2.0, block), 0.5)
        self.assertAlmostEqual(live.identity_confidence(4.0, block), 0.0)

    def test_identity_file_has_both_enrolment_sizes(self):
        self.assertEqual(live.load_identity_block(10)["references"], 10)
        self.assertEqual(live.load_identity_block(6)["references"], 5)


class ResolutionTests(unittest.TestCase):
    def test_lite_uses_more_pixels_for_video_files_than_for_a_webcam(self):
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            self.assertEqual(engine.PoseDetector("lite-stock", device="cpu").imgsz, 960)
            self.assertEqual(engine.PoseDetector("lite-stock", device="cpu", live=True).imgsz, 640)
            self.assertEqual(engine.PoseDetector("lite-stock", device="cpu", live=True, imgsz=800).imgsz, 800)
            self.assertEqual(engine.PoseDetector("accurate", device="cpu", live=True).imgsz, 1280)


class ScorerChoiceTests(unittest.TestCase):
    def test_v1_upper_is_the_default(self):
        self.assertEqual(engine.Engine.__init__.__defaults__[-1], None)
        self.assertEqual(engine.SCORERS[0], "v1-upper")
        self.assertNotIn("a-real", engine.SCORERS)

    def test_the_frozen_scorers_use_their_own_mapping(self):
        with mock.patch("courtvision.pose.frozen.saved_fit", return_value="fit"):
            model, calibration = engine.frozen_scorer("v1-upper")
        self.assertEqual(model, "fit")
        self.assertIn("norms", calibration)

    def test_deep_wraps_the_fusion_for_its_mapping(self):
        from courtvision.pose import deep_last
        with mock.patch("courtvision.pose.frozen.saved_fit", return_value="fit"):
            model, _ = engine.frozen_scorer("deep")
        self.assertIsInstance(model, deep_last.FusionDistance)

    def test_a_missing_fit_falls_back(self):
        with mock.patch("courtvision.pose.frozen.saved_fit", return_value=None):
            self.assertEqual(engine.frozen_scorer("v1-upper"), (None, None))


class ModelChoiceTests(unittest.TestCase):
    def test_the_source_decides_without_a_model(self):
        self.assertEqual(engine.default_model(live=True), "lite-general")
        self.assertEqual(engine.default_model(live=False), "lite-court")
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            self.assertEqual(engine.PoseDetector(device="cpu", live=True).choice, "lite-general")
            self.assertEqual(engine.PoseDetector(device="cpu", live=True).name, engine.LITE_STOCK)

    def test_the_four_options(self):
        self.assertEqual(set(engine.DETECTORS), {"lite-court", "lite-general", "accurate", "max"})
        self.assertEqual(engine.DETECTORS["lite-court"][0], engine.LITE_STUDENT)
        self.assertEqual(engine.DETECTORS["lite-general"][0], "yolo11n-pose")
        self.assertEqual(engine.DETECTORS["accurate"][0], "yolo11m-pose")
        self.assertEqual(engine.DETECTORS["max"], ("yolo11x-pose", {"file": 1920}))

    def test_max_is_for_video_files_only_and_never_the_default(self):
        self.assertNotIn("max", (engine.default_model(live=True), engine.default_model(live=False)))
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            self.assertEqual(engine.PoseDetector("max", device="cpu").imgsz, 1920)
            with self.assertRaisesRegex(ValueError, "video files only"):
                engine.PoseDetector("max", device="cpu", live=True)
            with self.assertRaisesRegex(ValueError, "video files only"):
                engine.PoseDetector("max", device="cpu", live=True, imgsz=640)


class MaxDisplayOnlyTests(unittest.TestCase):
    detector = type("Detector", (), {"choice": "max", "device": "cpu", "backend": "torch"})()

    def test_display_only_max_neither_enrols_nor_scores(self):
        with mock.patch.object(engine, "MAX_FEEDS_SCORERS", False):
            eng = new_engine(b2=tiny_b2(), detector=self.detector)
            self.assertTrue(eng.display_only)
            self.assertEqual(eng.start_enrolment("Cy", "right")["type"], "enrolment_refused")
            self.assertIsNone(eng.enrolment)
            events = run(eng, *stream(1))
        self.assertIn("release", [event["type"] for event in events])
        self.assertTrue(all(event["type"] != "shot_scored" for event in events))
        self.assertIn(engine.DISPLAY_ONLY_NOTE, [event.get("reason") for event in events])

    def test_max_scores_when_the_check_allows_it(self):
        with mock.patch.object(engine, "MAX_FEEDS_SCORERS", True):
            self.assertFalse(new_engine(detector=self.detector).display_only)
        other = type("Detector", (), {"choice": "accurate", "device": "cpu", "backend": "torch"})()
        with mock.patch.object(engine, "MAX_FEEDS_SCORERS", False):
            self.assertFalse(new_engine(detector=other).display_only)

    def test_earlier_names_still_work(self):
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            self.assertEqual(engine.PoseDetector("lite-stock", device="cpu").choice, "lite-general")

    def test_an_explicit_model_wins_over_the_source(self):
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            self.assertEqual(engine.PoseDetector("accurate", device="cpu", live=True).choice, "accurate")


def scored_bytes(event):
    """A shot_scored event as bytes, without the wall-clock fields (``latency_s``, ``compute_ms``)."""
    kept = {key: value for key, value in event.items() if key not in ("latency_s", "compute_ms")}
    return json.dumps(kept, sort_keys=True, default=lambda value: np.asarray(value).tolist()).encode()


class M3DisplayOnlyTests(unittest.TestCase):
    """Post-M3 task: with "m3", M3 only draws; the tracked and scored joints are stock Accurate's."""
    display = type("Detector", (), {"choice": "m3", "device": "cpu", "backend": "torch"})()

    def scored_run(self, with_display):
        rng = np.random.default_rng(1)
        references = [live.shot_window(*stream(1, peak_elbows=[168 + 2 * i])[::2], 1.55, "right")[0] for i in range(5)]
        eng = new_engine(b2=self.b2, display_detector=self.display if with_display else None)
        eng.set_profile(engine.Profile("tester", "right", np.array(references)))
        times, boxes, keypoints = stream(2, peak_elbows=[172, 160])
        keypoints = keypoints + rng.normal(0, 1.0, keypoints.shape) * [1, 1, 0]
        events, overlays = [], []
        for t, b, k in zip(times, boxes, keypoints):
            shown = k + [25.0, -10.0, 0.0]                                     # what M3 would draw: a visibly different skeleton
            result = eng.update(t, b[None], k[None], display=(b[None] + [25.0, -10.0, 25.0, -10.0], shown[None]) if with_display else None)
            events += result.events
            overlays.append((result.overlay, k, shown))
        return eng, [e for e in events if e["type"] == "shot_scored"], overlays

    @classmethod
    def setUpClass(cls):
        cls.b2 = tiny_b2()

    def test_the_scores_are_byte_identical_with_and_without_m3_display(self):
        plain, plain_scored, _ = self.scored_run(False)
        shown, shown_scored, _ = self.scored_run(True)
        self.assertEqual(len(plain_scored), 2)
        self.assertEqual([scored_bytes(e) for e in plain_scored], [scored_bytes(e) for e in shown_scored])
        self.assertEqual(plain.card["map"].tobytes(), shown.card["map"].tobytes())

    def test_m3_draws_and_accurate_is_tracked(self):
        eng, _, overlays = self.scored_run(True)
        overlay, tracked, drawn = overlays[-1]
        track = overlay["tracks"][0]
        self.assertEqual((overlay["display_model"], track["pose_source"]), ("m3", "m3"))
        np.testing.assert_array_equal(track["keypoints"], drawn)
        np.testing.assert_array_equal(eng.tracker.tracks[track["id"]].keypoints[-1], tracked)

    def test_without_an_overlapping_m3_person_the_tracked_joints_are_drawn(self):
        eng = new_engine(b2=self.b2, display_detector=self.display)
        times, boxes, keypoints = stream(1)
        overlay = eng.update(times[0], boxes[:1], keypoints[:1], display=(np.array([[0.0, 0.0, 10.0, 10.0]]), keypoints[:1] + 99)).overlay
        self.assertEqual(overlay["tracks"][0]["pose_source"], "accurate")
        np.testing.assert_array_equal(overlay["tracks"][0]["keypoints"], keypoints[0])

    def test_no_display_leaves_the_overlay_tracks_as_before(self):
        eng = new_engine(b2=self.b2)
        times, boxes, keypoints = stream(1)
        overlay = eng.update(times[0], boxes[:1], keypoints[:1]).overlay
        self.assertIsNone(overlay["display_model"])
        self.assertEqual(set(overlay["tracks"][0]), {"id", "box", "keypoints", "role"})

    def test_m3_is_for_video_files_only_and_scores_with_accurate(self):
        with self.assertRaises(ValueError):
            engine.make_detectors("m3", device="cpu", live=True)
        with mock.patch.object(engine, "PoseDetector", side_effect=lambda choice, **kw: type("D", (), {"choice": choice, "imgsz": 1280, "kw": kw})()), \
                mock.patch.object(engine.extract, "digest", return_value=engine.M3_DISPLAY_SHA256), \
                mock.patch.object(type(engine.M3_DISPLAY_PATH), "is_file", return_value=True):
            detector, display = engine.make_detectors("m3", device="cpu")
        self.assertEqual((detector.choice, display.choice), ("accurate", "m3"))
        self.assertEqual(display.kw["weights"], engine.M3_DISPLAY_PATH)
        self.assertEqual(display.kw["imgsz"], 1280)

    def test_other_choices_have_no_display_model(self):
        with mock.patch.object(engine.extract, "load_model", return_value=None):
            detector, display = engine.make_detectors("accurate", device="cpu")
        self.assertEqual((detector.choice, display), ("accurate", None))


class LiteModelTests(unittest.TestCase):
    def detector(self, model="lite", present=True, digest=engine.LITE_STUDENT_SHA256, **options):
        path = Path("student.pt")
        with mock.patch.object(engine, "LITE_STUDENT_PATH", path), mock.patch.object(Path, "is_file", return_value=present),                 mock.patch.object(engine.extract, "digest", return_value=digest), \
                mock.patch.object(engine.extract, "load_model", return_value="stock") as stock, \
                mock.patch.object(engine.extract, "load_weights", return_value="student") as student:
            return engine.PoseDetector(model, device="cpu", **options), stock, student

    def test_lite_is_the_student_at_the_same_input_sizes(self):
        detector, stock, _ = self.detector()
        stock.assert_not_called()
        self.assertEqual((detector.model, detector.imgsz), ("student", 960))
        self.assertEqual(self.detector(live=True)[0].imgsz, 640)

    def test_flag_keeps_stock(self):
        detector, _, student = self.detector("lite-stock")
        student.assert_not_called()
        self.assertEqual((detector.model, detector.name), ("stock", "yolo11n-pose"))

    def test_missing_weights_warn_and_use_stock(self):
        with self.assertWarnsRegex(UserWarning, "falls back to stock"):
            detector = self.detector(present=False)[0]
        self.assertEqual((detector.model, detector.name), ("stock", "yolo11n-pose"))

    def test_wrong_file_is_refused(self):
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.detector(digest="0" * 64)

    def test_given_weights_are_not_replaced(self):
        detector, _, student = self.detector(weights="other.pt")
        student.assert_called_once_with("other.pt")
        self.assertEqual(detector.name, "other")


class LiveScoringTests(unittest.TestCase):
    def test_percentile_score(self):
        references = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(live.percentile_score(0.5, references), 100.0)
        self.assertEqual(live.percentile_score(9.0, references), 0.0)
        self.assertAlmostEqual(live.percentile_score(3.0, references), 50.0)
        self.assertAlmostEqual(live.percentile_score(3.5, references), 37.5)

    def test_feedback_names_the_deviating_joint(self):
        b2 = tiny_b2()
        references = [live.shot_window(*stream(1, peak_elbows=[170 + i])[::2], 1.55, "right")[0] for i in range(5)]
        times, boxes, keypoints = stream(1)
        keypoints = keypoints.copy()
        late = times > 1.3
        keypoints[late, 8, 0] += 60.0                                          # shooting elbow pushed outwards
        window, _ = live.shot_window(times, keypoints, 1.55, "right")
        card = live.FormScorer(np.array(references), b2).score(window)
        self.assertEqual(card["top"]["name"], "shooting elbow")
        self.assertIn("shooting elbow", card["sentence"])
        self.assertIn(card["top"]["direction"], ("further out", "higher", "lower", "closer in"))

    def test_mirrored_joint_for_left_handed_players(self):
        eng = new_engine()
        eng.profile = engine.Profile("lefty", "left", np.zeros((1, 48, 17, 3)))
        self.assertEqual(eng.mirrored_joint(8), 7)                             # window's shooting elbow = image left elbow
        self.assertEqual(eng.mirrored_joint(9), 10)
        self.assertEqual(eng.mirrored_joint(0), 0)
        eng.profile = engine.Profile("righty", "right", np.zeros((1, 48, 17, 3)))
        self.assertEqual(eng.mirrored_joint(8), 8)


RED, NAVY = (30, 30, 200), (120, 40, 20)                                     # BGR shirts


def painted(people, size=(800, 1280)):
    """A plain frame with each (cx, cy, height, colour) person's torso painted; returns (frame, boxes, keypoints)."""
    frame = np.full(size + (3,), 90, np.uint8)
    boxes, keypoints = [], []
    for cx, cy, tall, colour in people:
        k = person(cx, cy, tall)
        x1, y1 = k[[5, 6, 11, 12], :2].min(axis=0).astype(int)
        x2, y2 = k[[5, 6, 11, 12], :2].max(axis=0).astype(int)
        frame[y1:y2, x1:x2] = colour
        boxes.append(box(cx, cy, tall))
        keypoints.append(k)
    return frame, np.array(boxes).reshape(-1, 4), np.array(keypoints).reshape(-1, 17, 3)


class ReacquireTests(unittest.TestCase):
    def setUp(self):
        self.eng = new_engine()
        self.eng.frame_size = (1280, 800)
        self.t = 0.0

    def step(self, people, frames=1):
        events = []
        for _ in range(frames):
            self.t += 1 / FPS
            frame, boxes, keypoints = painted(people)
            events += self.eng.update(self.t, boxes, keypoints, frame).events
        return events

    def select_red(self):
        self.step([(400, 400, 400, RED)], 10)
        self.eng.select_player(400, 400)
        self.step([(400, 400, 400, RED)], 10)
        self.assertIsNotNone(self.eng.signature)

    def test_same_colour_reattaches_after_a_long_gap(self):
        self.select_red()
        self.assertEqual(self.step([], int(5 * FPS)), [])
        self.assertEqual(self.eng.overlay()["selection"], "searching")
        self.assertIsNone(self.eng.shooter)
        events = self.step([(700, 400, 300, RED)], 3)
        record = [e for e in events if e["type"] == "player_reacquired"]
        self.assertEqual(len(record), 1)
        self.assertEqual(record[0]["method"], "colour")
        self.assertAlmostEqual(record[0]["gap_s"], 5.1, delta=0.2)
        self.assertLess(record[0]["colour_distance"], 0.1)
        self.assertEqual(len(self.eng.reacquisitions), 1)
        self.assertEqual(self.eng.overlay()["selection"], "selected")
        self.assertEqual(self.eng.shooter, record[0]["new_track"])

    def test_a_different_colour_never_reattaches_and_expires_after_10_s(self):
        self.select_red()
        events = self.step([], int(3 * FPS)) + self.step([(500, 400, 400, NAVY)], int(8 * FPS))
        self.assertNotIn("player_reacquired", [e["type"] for e in events])
        self.assertEqual([e["type"] for e in events].count("player_lost"), 1)
        self.assertEqual(self.eng.overlay()["message"], engine.LOST_MESSAGE)
        self.assertEqual(self.eng.overlay()["selection"], "lost")

    def test_the_closest_colour_wins(self):
        self.select_red()
        self.step([], 10)
        pink = (70, 50, 190)
        events = self.step([(300, 400, 300, pink), (800, 400, 300, RED)], 3)
        record = [e for e in events if e["type"] == "player_reacquired"][0]
        tracks = {tr["id"]: tr for tr in self.eng.overlay()["tracks"]}
        self.assertGreater(tracks[record["new_track"]]["box"][0], 500)

    def test_implausible_position_is_refused(self):
        self.select_red()
        self.step([], 6)                                                       # 0.2 s lost: about 1.7 heights allowed
        far = self.step([(1190, 400, 400, RED)], 5)
        self.assertFalse([e for e in far if e["type"] == "player_reacquired"])

    def test_implausible_size_is_refused(self):
        self.select_red()
        self.step([], 6)
        small = self.step([(400, 400, 100, RED)], 5)                            # a quarter of the height
        self.assertFalse([e for e in small if e["type"] == "player_reacquired"])

    def test_one_matching_frame_is_not_enough(self):
        self.select_red()
        self.step([], 20)                                                      # 0.67 s: the old track has been dropped
        self.assertFalse(self.step([(500, 400, 400, RED)], engine.COLOUR_FRAMES - 1))
        self.assertTrue(self.eng.streaks)
        self.step([], 1)
        self.assertFalse(self.eng.streaks)                                     # the run of matches restarts

    def test_a_person_seen_with_the_player_is_not_the_player(self):
        self.step([(300, 400, 400, RED), (900, 400, 400, RED)], 10)
        self.eng.select_player(300, 400)
        self.step([(300, 400, 400, RED), (900, 400, 400, RED)], 10)
        events = self.step([(900, 400, 400, RED)], 30)
        self.assertNotIn("player_reacquired", [e["type"] for e in events])

    def test_a_silent_track_swap_starts_a_new_search(self):
        self.select_red()
        before = self.eng.selected
        events = self.step([(400, 400, 400, NAVY)], engine.SWAP_FRAMES + 2)    # same box, another shirt
        self.assertEqual([e["type"] for e in events], ["player_swap_detected"])
        self.assertEqual(self.eng.overlay()["selection"], "searching")
        self.assertIsNone(self.eng.shooter)
        events = self.step([(400, 400, 400, NAVY), (800, 400, 400, RED)], 4)
        record = [e for e in events if e["type"] == "player_reacquired"][0]
        self.assertEqual(record["old_track"], before)
        chosen = next(tr for tr in self.eng.overlay()["tracks"] if tr["role"] == "selected")
        self.assertGreater(chosen["box"][0], 500)

    def test_an_overlapping_person_does_not_change_the_signature(self):
        self.select_red()
        signature = self.eng.signature.copy()
        self.step([(400, 400, 400, RED), (420, 400, 400, NAVY)], 30)
        np.testing.assert_array_equal(self.eng.signature, signature)

    def test_a_matching_new_person_overlapped_by_another_waits(self):
        self.select_red()
        self.step([], 20)
        events = self.step([(700, 400, 300, RED), (740, 400, 300, NAVY)], 5)
        self.assertNotIn("player_reacquired", [e["type"] for e in events])

    def test_a_cut_off_person_gives_no_signature(self):
        frame, boxes, keypoints = painted([(1250, 400, 400, RED)])
        self.assertIsNone(engine.torso_signature(frame, keypoints[0], boxes[0]))
        self.assertIsNone(engine.torso_signature(None, keypoints[0], boxes[0]))


class SelectionTests(unittest.TestCase):
    def two_people(self, eng, t, b_visible=True):
        boxes, keypoints = [box(300, 400, 300)], [person(300, 400, 300)]
        if b_visible:
            boxes.append(box(900, 400, 400))
            keypoints.append(person(900, 400, 400))
        return eng.update(t, np.array(boxes), np.array(keypoints))

    def test_click_selects_and_survives_a_short_gap(self):
        eng = new_engine()
        eng.frame_size = (1280, 800)
        for i in range(5):
            self.two_people(eng, i / FPS)
        left = next(tr["id"] for tr in eng.overlay()["tracks"] if tr["box"][0] < 500)
        self.assertEqual(eng.select_player(310, 420), left)                    # inside the left box
        self.assertEqual(eng.overlay()["selection"], "selected")
        right = eng.select_player(1250, 50)                                    # outside every box: nearest
        self.assertNotEqual(right, left)
        t = 5 / FPS
        events = []
        for i in range(int(0.6 * FPS)):                                       # right person gone 0.6 s
            t += 1 / FPS
            events += self.two_people(eng, t, b_visible=False).events
        for i in range(3):
            t += 1 / FPS
            events += self.two_people(eng, t).events
        self.assertIn("player_reacquired", [e["type"] for e in events])
        self.assertNotIn("player_lost", [e["type"] for e in events])
        current = eng.overlay()
        chosen = next(tr for tr in current["tracks"] if tr["role"] == "selected")
        self.assertGreater(chosen["box"][0], 500)                              # still the right person
        for i in range(int(1.5 * FPS)):                                       # gone for 1.5 s: lost
            t += 1 / FPS
            events += self.two_people(eng, t, b_visible=False).events
        self.assertIn("player_lost", [e["type"] for e in events])
        self.assertEqual(eng.overlay()["message"], engine.LOST_MESSAGE)
        self.assertIsNone(eng.shooter)
        eng.clear_selection()
        self.two_people(eng, t + 1 / FPS)
        self.assertEqual(eng.overlay()["selection"], "auto")
        self.assertIsNotNone(eng.shooter)

    def test_automatic_choice_is_the_largest_central_person(self):
        eng = new_engine()
        eng.frame_size = (1280, 800)
        self.two_people(eng, 0.0)
        shooter = next(tr for tr in eng.overlay()["tracks"] if tr["id"] == eng.shooter)
        self.assertGreater(shooter["box"][0], 500)                             # the larger person on the right


if __name__ == "__main__":
    unittest.main()
