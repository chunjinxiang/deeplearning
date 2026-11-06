"""Tests for the 6 Nov session intake. None of them reads session footage."""
import ast
import unittest
from pathlib import Path

from courtvision.pose import session

ROOT = Path(__file__).resolve().parents[1]
SCORERS = {"baselines", "combined", "comparator", "dense", "evaluate", "fusion", "generalisation", "lifting", "live", "models", "motionbert",
           "score_diagnosis", "train", "viewaug"}


class LockedFootageTests(unittest.TestCase):
    def test_the_module_imports_no_scorer(self):
        tree = ast.parse((ROOT / "courtvision/pose/session.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names |= {node.module.rsplit(".", 1)[-1], *(alias.name for alias in node.names)}
            elif isinstance(node, ast.Import):
                names |= {alias.name.rsplit(".", 1)[-1] for alias in node.names}
        self.assertEqual(names & SCORERS, set())


class RecordingIdTests(unittest.TestCase):
    def test_individual_recordings_lose_their_names(self):
        ids = session.recording_ids(["individual_ann_bo", "individual_cy_di", "3ppl", "4ppl_part1"])
        self.assertEqual(list(ids), ["individual_1", "individual_2", "3ppl", "4ppl_part1"])
        self.assertEqual(ids["individual_2"], "individual_cy_di")

    def test_numbering_follows_the_given_order(self):
        self.assertEqual(session.recording_ids(["individual_b", "individual_a"])["individual_1"], "individual_b")

    def test_names_get_shooter_ids_in_first_seen_order(self):
        self.assertEqual(session.names_in(["individual_ann_bo", "3ppl", "individual_cy_ann"]), {"ann": "p1", "bo": "p2", "cy": "p3"})


class ManifestTests(unittest.TestCase):
    def test_committed_file_uses_the_id(self):
        from unittest import mock
        path = Path("individual_ann_bo.MOV")
        details = {"duration_s": 1.0, "resolution": "1920x1080", "fps": 30.0, "frames": 30, "recorded_utc": "2026-11-06T01:00:00Z"}
        with mock.patch.object(session, "probe", return_value=details), mock.patch.object(session, "digest", return_value="0" * 64):
            row = session.manifest_row(path, "individual_1", "A")
        self.assertEqual(row["file"], "A/individual_1.MOV")
        self.assertNotIn("ann", " ".join(str(value) for value in row.values()))

    def test_columns_cover_the_task(self):
        for column in ("file", "phone", "recording", "duration_s", "resolution", "fps", "sha256"):
            self.assertIn(column, session.MANIFEST_COLUMNS)


if __name__ == "__main__":
    unittest.main()
