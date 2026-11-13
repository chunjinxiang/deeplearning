"""Video-selection contracts; fixtures verify I/O, not basketball accuracy."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import json
import unittest

import cv2
import numpy as np

from courtvision import video_paths as paths, shot_chart as chart
from courtvision import camera_alignment as camera, basic_detector as basic
from courtvision import video_workflow as workflow


class VideoPathTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / "data/videos"
        self.folder.mkdir(parents=True)
        self.notebook = self.root / "notebooks/integration"
        self.notebook.mkdir(parents=True)
        self.root_patch = patch.object(paths, "get_project_root", return_value=self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_root_is_derived_from_module_not_working_directory(self):
        self.root_patch.stop()
        expected = Path(paths.__file__).resolve().parents[1]
        with chdir(self.notebook):
            self.assertEqual(paths.get_project_root(), expected)
            self.assertEqual(paths.video_directory(), expected / "data/videos")

    def test_filename_resolves_identically_from_root_and_notebook(self):
        target = self.folder / "My game.MOV"
        target.touch()
        for cwd in [self.root, self.notebook]:
            with chdir(cwd):
                self.assertEqual(paths.resolve_video_path(target.name), target)
                self.assertEqual(paths.resolve_video_path(Path(target.name)), target)

    def test_available_files_are_sorted_and_case_insensitive(self):
        for name in ["b.MOV", "A.mp4", "notes.txt", ".gitkeep"]:
            (self.folder / name).touch()
        (self.folder / "directory.mp4").mkdir()
        self.assertEqual([p.name for p in paths.available_videos()], ["A.mp4", "b.MOV"])

    def test_all_supported_extensions_and_uppercase_variants_resolve(self):
        for suffix in paths.VIDEO_SUFFIXES:
            for ext in [suffix, suffix.upper()]:
                target = self.folder / ("clip" + ext)
                target.touch()
                self.assertEqual(paths.resolve_video_path(target.name), target.resolve())

    def test_missing_video_lists_available_files_and_canonical_location(self):
        (self.folder / "known.mp4").touch()
        with self.assertRaises(FileNotFoundError) as error:
            paths.resolve_video_path("missing.MOV")
        self.assertIn("known.mp4", str(error.exception))
        self.assertIn(str(self.folder), str(error.exception))
        self.assertIn("VIDEO_NAME", str(error.exception))

    def test_missing_directory_is_empty_and_not_created_on_read(self):
        self.folder.rmdir()
        self.assertEqual(paths.available_videos(), [])
        with self.assertRaisesRegex(FileNotFoundError, r"Available videos: \(none\)"):
            paths.resolve_video_path("missing.mp4")
        self.assertFalse(self.folder.exists())

    def test_same_name_in_cwd_or_legacy_directory_is_not_a_fallback(self):
        (self.root / "clip.mp4").touch()
        (self.root / "videos").mkdir()
        (self.root / "videos/clip.mp4").touch()
        with chdir(self.root), self.assertRaises(FileNotFoundError):
            paths.resolve_video_path("clip.mp4")

    def test_explicit_legacy_project_relative_path_keeps_its_identity(self):
        old = self.root / "videos/clip.mp4"
        old.parent.mkdir()
        old.write_bytes(b"legacy video")
        (self.folder / "clip.mp4").write_bytes(b"different video")
        with chdir(self.notebook):
            self.assertEqual(paths.resolve_video_path("videos/clip.mp4"), old)
            self.assertEqual(paths.resolve_video_path("clip.mp4"), self.folder / "clip.mp4")

    def test_explicit_external_absolute_path_is_backward_compatible(self):
        with TemporaryDirectory() as external:
            target = Path(external).resolve() / "outside.avi"
            target.touch()
            with chdir(self.notebook):
                self.assertEqual(paths.resolve_video_path(target), target)

    def test_relative_path_cannot_depend_on_parent_working_directory(self):
        with self.assertRaisesRegex(ValueError, "inside the project"):
            paths.resolve_video_path("../outside.mp4")

    def test_invalid_selection_and_unsupported_file_are_actionable(self):
        for value in [None, 5, "", "   "]:
            with self.assertRaisesRegex(ValueError, "nonempty"):
                paths.resolve_video_path(value)
        (self.folder / "notes.txt").touch()
        with self.assertRaisesRegex(ValueError, "Unsupported video extension"):
            paths.resolve_video_path("notes.txt")

    def test_actual_video_metadata_and_full_range_from_notebook_cwd(self):
        target = self.folder / "actual.AVI"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"MJPG"), 25., (64, 48))
        self.assertTrue(writer.isOpened())
        for i in range(8):
            writer.write(np.full((48, 64, 3), i * 20, np.uint8))
        writer.release()
        with chdir(self.notebook):
            video = chart.inspect_video(target.name)
        self.assertEqual(video.path, target)
        self.assertEqual((video.width, video.height, video.frames, video.fps), (64, 48, 8, 25.))
        self.assertEqual(workflow.selected_frame_count(video), 8)

    def test_supported_suffix_does_not_bypass_decoder_validation(self):
        (self.folder / "broken.mpeg").write_bytes(b"not a video")
        with self.assertRaisesRegex(ValueError, "OpenCV cannot open"):
            chart.inspect_video("broken.mpeg")

    def test_mpeg_estimated_count_cannot_silently_shorten_selection(self):
        target = self.folder / "count.mpg"
        target.touch()
        for reported in [2, 3]:
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.get.side_effect = lambda key: {cv2.CAP_PROP_FPS:25., cv2.CAP_PROP_FRAME_COUNT:reported,
                cv2.CAP_PROP_FRAME_WIDTH:64, cv2.CAP_PROP_FRAME_HEIGHT:48}[key]
            cap.read.return_value = (True, np.zeros((48,64,3), np.uint8))
            cap.grab.side_effect = [True, True, False]  # Three actual frames total.
            with patch.object(chart.cv2, "VideoCapture", return_value=cap), patch("builtins.print"):
                if reported == 2:
                    with self.assertRaisesRegex(ValueError, "No shortened frame range"):
                        chart.inspect_video(target.name)
                else:
                    self.assertEqual(chart.inspect_video(target.name).frames, 3)
            cap.release.assert_called_once()

    def test_copied_video_keeps_identity_but_other_content_is_rejected(self):
        from dataclasses import replace
        target = self.folder / "copy.MOV"
        target.write_bytes(b"same recording")
        original = chart.VideoInfo(self.root / "old.MOV", 30., 20, 320, 240, chart.pipeline.sha256(target))
        relocated = replace(original, path=paths.resolve_video_path("copy.MOV"))
        cal = camera.make_calibration(original, [[60,220],[80,60],[220,60],[240,220]], 0)
        cal.metadata["verified"] = True
        hoop = basic.make_hoop_reference(original, [100,60,140,75])
        hoop["confirmed"] = True
        camera.validate_for_video(cal, relocated)
        basic.validate_reference(hoop, relocated)
        foreign = replace(relocated, sha256="another_recording")
        with self.assertRaises(ValueError): camera.validate_for_video(cal, foreign)
        with self.assertRaises(ValueError): basic.validate_reference(hoop, foreign)

    def test_new_video_has_setup_required_instead_of_foreign_references(self):
        video = chart.VideoInfo(self.folder / "new.mp4", 30., 20, 320, 240, "new_recording")
        with self.assertRaisesRegex(ValueError, "Setup required"):
            workflow.require_references(self.root, video, 20)

    def test_main_notebook_selects_once_without_changing_stage_structure(self):
        root = Path(paths.__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb").read_text(encoding="utf-8"))
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        numbered = [s.splitlines()[0] for s in code if s.startswith("# Q")]
        self.assertEqual(numbered, [f"# Q{i}" for i in range(1, 16)])
        self.assertEqual(sum("VIDEO_NAME = " in s for s in code), 1)
        q2 = next(s for s in code if s.startswith("# Q2\n"))
        self.assertIn("resolve_video_path(VIDEO_NAME)", q2)
        self.assertIn("MAX_TEST_FRAMES = None", q2)
        self.assertNotIn("Downloads", "\n".join(code))


if __name__ == "__main__":
    unittest.main()
