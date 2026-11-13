"""Notebook navigation/build contracts; no research notebook or media execution."""
from contextlib import chdir, redirect_stdout
import ast
import csv
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nbformat

from tools.court_registration_v2 import build_notebook


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv"


class NotebookStoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.numbered = {row["sequence_number"]: row for row in cls.rows if row["sequence_number"]}

    def test_manifest_has_one_canonical_notebook_per_step_and_no_final_copy(self):
        self.assertEqual(set(self.numbered), {f"{n:02d}" for n in range(1, 14)})
        paths = [row["new_path"] for row in self.rows]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(set(paths), {p.relative_to(ROOT).as_posix() for p in (ROOT / "notebooks").rglob("*.ipynb")})
        for row in self.rows:
            with self.subTest(path=row["new_path"]):
                target = ROOT / row["new_path"]
                self.assertTrue(target.is_file())
                if row["rename_status"] in {"RENAMED_IN_PLACE", "RENAMED_AND_MOVED"}:
                    self.assertFalse((ROOT / row["original_path"]).exists())
                    if row["rename_status"] == "RENAMED_IN_PLACE":
                        self.assertEqual(Path(row["original_path"]).parent, Path(row["new_path"]).parent)
                    self.assertTrue(target.name.startswith(row["sequence_number"] + "_"))
                else:
                    self.assertEqual(row["rename_status"], "BLOCKED")
                    self.assertEqual(row["original_path"], row["new_path"])
        self.assertEqual(Path(self.numbered["12"]["new_path"]).parent, Path("notebooks/court_registration"))
        self.assertEqual(self.numbered["13"]["new_path"], "notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb")

    def test_current_navigation_notebook_links_resolve(self):
        for name in ("README.md", "notebooks/README.md", "notebooks/integration/README.md",
                     "docs/README.md", "docs/COURTVISION_RESEARCH_STORYLINE.md",
                     "docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md", "courtvision/court_registration_v2/README.md"):
            path = ROOT / name
            targets = re.findall(r"\]\(([^)]+\.ipynb(?:#[^)]*)?)\)", path.read_text(encoding="utf-8"))
            self.assertTrue(targets, name)
            for target in targets:
                with self.subTest(document=name, target=target):
                    self.assertTrue((path.parent / target.split("#", 1)[0]).resolve().is_file())

    def test_active_python_notebook_path_literals_resolve(self):
        for folder in ("courtvision", "tools", "tests", "scripts"):
            for path in (ROOT / folder).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        for target in re.findall(r"notebooks/[A-Za-z0-9_/.-]+\.ipynb", node.value):
                            with self.subTest(source=path.name, target=target):
                                self.assertTrue((ROOT / target).is_file(), target)

    def test_builder_uses_numbered_target_without_executing_notebook(self):
        row = self.numbered["12"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(build_notebook, "ROOT", root), patch("sys.argv", ["build_notebook.py"]), redirect_stdout(io.StringIO()):
                build_notebook.main()
            target = root / row["new_path"]
            self.assertTrue(target.is_file())
            self.assertFalse((root / row["original_path"]).exists())
            generated = nbformat.read(target, as_version=4)
            nbformat.validate(generated)
            canonical = nbformat.read(ROOT / row["new_path"], as_version=4)
            self.assertEqual([(c.cell_type, c.source) for c in generated.cells],
                             [(c.cell_type, c.source) for c in canonical.cells])
            edited = json.loads(target.read_text(encoding="utf-8"))
            edited["cells"][0]["source"] = ["User-edited fixture; do not overwrite."]
            target.write_text(json.dumps(edited), encoding="utf-8")
            saved = target.read_bytes()
            with patch.object(build_notebook, "ROOT", root), patch("sys.argv", ["build_notebook.py"]):
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                    build_notebook.main()
            self.assertEqual(target.read_bytes(), saved)

    def test_backend_helpers_remain_importable_without_loading_a_video(self):
        from tools import backend_walkthrough, backend_range_controls, calibration_picker, run_backend_demo
        from courtvision.backend.detection import LocalYoloDetector
        from courtvision.court_registration_v2.video_tracking import RegistrationTracker

        self.assertTrue(callable(backend_walkthrough.WalkthroughRun))
        self.assertTrue(callable(backend_range_controls.FrameRangeControls))
        self.assertTrue(callable(calibration_picker.pick_corners))
        self.assertTrue(callable(LocalYoloDetector))
        self.assertTrue(callable(RegistrationTracker))
        self.assertTrue(run_backend_demo.ANCHOR.is_file())

    def test_renamed_walkthrough_initializes_from_both_working_directories(self):
        """Execute the actual controls; fail on accidental media/model/session startup."""
        from courtvision.backend.service import CourtVisionService
        import cv2
        import torch

        target = ROOT / self.numbered["13"]["new_path"]
        notebook = nbformat.read(target, as_version=4)
        previous_cv_threads, previous_torch_threads = cv2.getNumThreads(), torch.get_num_threads()
        try:
            for directory in (ROOT, target.parent):
                with self.subTest(directory=directory), chdir(directory), \
                     patch("sys.path", list(sys.path)), \
                     patch("IPython.display.display"), redirect_stdout(io.StringIO()), \
                     patch("cv2.VideoCapture", side_effect=AssertionError("No video on startup")) as decoder, \
                     patch("courtvision.backend.detection.LocalYoloDetector", side_effect=AssertionError("No model on startup")) as detector, \
                     patch.object(CourtVisionService, "create_session", side_effect=AssertionError("No session on startup")) as session:
                    scope = {}
                    for index, cell in enumerate(notebook.cells):
                        if cell.cell_type == "code":
                            exec(compile(cell.source, str(target) + f":cell{index}", "exec"), scope)
                    self.assertEqual(scope["ROOT"], ROOT)
                    self.assertIsNone(scope["work"])
                    self.assertEqual(scope["mode"].value, "A")
                    scope["mode"].value = "B"
                    self.assertIsNone(scope["chosen_video"])
                    self.assertIsNone(scope["work"])
                    self.assertEqual(scope["ui_errors"], [])
                    decoder.assert_not_called()
                    detector.assert_not_called()
                    session.assert_not_called()
                    scope["cleanup"]()
        finally:
            cv2.setNumThreads(previous_cv_threads)
            torch.set_num_threads(previous_torch_threads)


if __name__ == "__main__":
    unittest.main()
