"""Notebook navigation/build contracts; no research notebook or media execution."""
from contextlib import redirect_stdout
import ast
import csv
import io
import json
from pathlib import Path
import re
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
                if row["rename_status"] == "RENAMED_IN_PLACE":
                    self.assertFalse((ROOT / row["original_path"]).exists())
                    self.assertEqual(Path(row["original_path"]).parent, Path(row["new_path"]).parent)
                    self.assertTrue(target.name.startswith(row["sequence_number"] + "_"))
                else:
                    self.assertEqual(row["rename_status"], "BLOCKED")
                    self.assertEqual(row["original_path"], row["new_path"])
        self.assertEqual(self.numbered["13"]["new_path"], "notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb")

    def test_current_navigation_notebook_links_resolve(self):
        for name in ("README.md", "notebooks/README.md", "docs/COURTVISION_RESEARCH_STORYLINE.md"):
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


if __name__ == "__main__":
    unittest.main()
