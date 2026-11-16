"""The score card's sentence agrees with its phase scores (courtvision/pose/live.py, ``feedback_sentence``). Text only: the score, the
phase scores and the flagged joint stay exactly as before, checked on saved development shots (tests/fixtures/feedback_cards.json, made
with the code before the change)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from courtvision.pose import live  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/feedback_cards.json"
LABEL = "shooting elbow higher than your usual shots"


class SentenceTests(unittest.TestCase):
    def test_thresholds_come_from_the_mapping_anchors(self):
        self.assertEqual((live.PHASE_LOW, live.PHASE_GAP), (live.ANCHOR_FAULT, live.ANCHOR_CLEAN - live.ANCHOR_FAULT))

    def test_a_phase_below_the_low_bar_is_named(self):
        sentence = live.feedback_sentence("release", LABEL, False, {"load": 88, "set": 81, "release": 77, "follow-through": 4})
        self.assertEqual(sentence, "Follow-through: further from your usual shots than the other phases (4/100). "
                                   f"Largest joint difference: {LABEL}, in release.")

    def test_a_phase_far_below_the_others_is_named(self):
        sentence = live.feedback_sentence("set", LABEL, False, {"load": 98, "set": 96, "release": 55, "follow-through": 97})
        self.assertTrue(sentence.startswith("Release: further from your usual shots than the other phases (55/100)."))

    def test_agreeing_phases_keep_the_close_sentence_word_for_word(self):
        sentence = live.feedback_sentence("set", LABEL, False, {"load": 82, "set": 70, "release": 64, "follow-through": 75})
        self.assertEqual(sentence, f"Set: close to your usual shots (largest difference: {LABEL})")

    def test_the_deviates_sentence_is_unchanged(self):
        sentence = live.feedback_sentence("load", LABEL, True, {"load": 5, "set": 90, "release": 90, "follow-through": 2})
        self.assertEqual(sentence, f"Load: {LABEL}")


def saved_data_here():
    from courtvision.pose import datasets, frozen
    return FIXTURE.is_file() and (frozen.FOLDER / "v1-upper.pkl").is_file() and Path(datasets.KEYPOINTS).is_dir()


@unittest.skipUnless(saved_data_here(), "needs the frozen V1 upper fit and the stored own keypoints (not committed)")
class SavedShotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.pose import distill_eval
        from courtvision.pose import datasets, final_tests, frozen, score_diagnosis
        fits = frozen.load(["V1 upper"])
        model, mapping = final_tests.distance_model("V1 upper", fits["V1 upper"]), final_tests.mapping_of("V1 upper")
        _, table = score_diagnosis.own_shots()
        index = distill_eval.adaptation_index().set_index("shot_uid", drop=False)
        groups = {score_diagnosis.group_name(k): index.loc[g.shot_uid] for k, g in score_diagnosis.players(table).items()}
        cls.cards = {}
        for name, group in groups.items():
            windows = distill_eval.usable_windows(group, datasets.KEYPOINTS)
            uids = list(windows)
            profile = live.FormScorer(np.array([windows[u] for u in uids[:10]]), model, legs=live.final_part("lower"),
                                      identity=live.final_b2(), calibration=mapping)
            later = [windows[u] for u in uids[10:]]
            variants = {("clean", 0): np.array(later), **final_tests.faulted(later, knee=False)}
            for (kind, size), batch in variants.items():
                for uid, window in zip(uids[10:], batch):
                    cls.cards[(name, uid, kind, float(size))] = profile.score(window)
        cls.saved = json.loads(FIXTURE.read_text(encoding="utf-8"))["cards"]

    def test_scores_phases_and_flagged_joint_are_identical_and_only_contradicting_sentences_change(self):
        changed = 0
        for row in self.saved:
            card = self.cards[(row["group"], row["shot"], row["variant"], float(row["size"]))]
            self.assertEqual(card["score"], row["score"])
            self.assertEqual(card["phases"], row["phases"])
            self.assertEqual(card["top"], row["top"])
            lowest, value = min(card["phases"].items(), key=lambda item: item[1])
            others = float(np.median([v for k, v in card["phases"].items() if k != lowest]))
            contradicts = "close to your usual shots" in row["sentence_before"] and (value < live.PHASE_LOW or value <= others - live.PHASE_GAP)
            if contradicts:
                changed += 1
                self.assertTrue(card["sentence"].startswith(f"{lowest.capitalize()}: further from your usual shots"))
                self.assertNotIn("close to your usual shots", card["sentence"])
            else:
                self.assertEqual(card["sentence"], row["sentence_before"])
        self.assertEqual(changed, 21)


if __name__ == "__main__":
    unittest.main()
