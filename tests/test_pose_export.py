"""Exports, parity and the benchmark tool. No model, export or GPU is needed."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from courtvision.pose import deploy, deploy_eval, export

ROOT = Path(__file__).resolve().parents[1]


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExportListTests(unittest.TestCase):
    def test_the_app_models_at_the_app_sizes(self):
        self.assertEqual(export.MODELS["lite-general"], ("yolo11n-pose", (960, 640)))
        self.assertEqual(export.MODELS["lite-court"][1], (960, 640))
        self.assertEqual(export.MODELS["accurate"], ("yolo11m-pose", (1280,)))
        self.assertEqual(export.INT8, ("lite-general", "lite-court"))

    def test_max_is_tensorrt_only(self):
        self.assertEqual(export.MODELS["max"], ("yolo11x-pose", (1920,)))
        self.assertEqual(export.TENSORRT_ONLY, ("max",))
        with mock.patch.object(export, "export_one") as one:
            export.export_pose()
        self.assertNotIn("yolo11x-pose", [call.args[0] for call in one.call_args_list])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(deploy, "EXPORTS", Path(folder)), mock.patch.object(export, "export_one") as one:
            export.export_tensorrt()                                         # never the real exports folder
        self.assertIn(("yolo11x-pose", 1920, "tensorrt"), [call.args for call in one.call_args_list])

    def test_the_build_leaves_no_onnx_option_for_max(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(deploy, "EXPORTS", Path(folder)), mock.patch.object(export, "export_one"):
            stray = deploy.export_path("yolo11x-pose", 1920, "onnx")
            stray.write_bytes(b"")
            export.export_tensorrt()
            self.assertFalse(stray.exists())
            stray.write_bytes(b"")
            self.assertNotIn("max", [row[1] for row in deploy_eval.exports()])

    def test_calibration_uses_old_own_frames_only(self):
        with tempfile.TemporaryDirectory() as folder:
            images = Path(folder) / "images/own_train"
            images.mkdir(parents=True)
            for n in range(400):
                (images / f"IMG_3110_{n:06d}.jpg").write_bytes(b"")
            with mock.patch.object(export.distill, "OUT", Path(folder)), mock.patch.object(export, "CALIBRATION", Path(folder) / "calibration"):
                path = export.calibration_yaml()
            listed = (Path(folder) / "calibration/calibration.txt").read_text(encoding="utf-8").split()
        self.assertEqual(len(listed), export.CALIBRATION_FRAMES)
        self.assertTrue(all("IMG_3110" in name for name in listed))
        self.assertEqual(path.name, "calibration.yaml")

    def test_a_folder_is_hashed_over_its_files(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "x_openvino_model"
            model.mkdir()
            (model / "a.xml").write_text("a", encoding="utf-8")
            (model / "a.bin").write_bytes(b"12345")
            size, first = export.size_and_hash(model)
            (model / "a.bin").write_bytes(b"12346")
            self.assertEqual(size, 6)
            self.assertNotEqual(first, export.size_and_hash(model)[1])


class ParityTests(unittest.TestCase):
    def person(self, x, shift=0.0):
        box = np.array([[x, 0.0, x + 50.0, 100.0]])
        points = np.zeros((1, 17, 3))
        points[0, :, 0], points[0, :, 1], points[0, :, 2] = x + 10 + shift, np.linspace(5, 95, 17), 0.9
        return box, points

    def test_the_same_detections_differ_by_zero(self):
        frame = self.person(0)
        row = deploy_eval.keypoint_difference([frame], [frame])
        self.assertEqual((row["mean_difference_box_heights"], row["matched_share"], row["extra_people"]), (0.0, 1.0, 0))

    def test_the_difference_is_in_box_heights(self):
        row = deploy_eval.keypoint_difference([self.person(0)], [self.person(0, shift=5.0)])
        self.assertAlmostEqual(row["mean_difference_box_heights"], 0.05)

    def test_a_missed_person_is_counted(self):
        row = deploy_eval.keypoint_difference([self.person(0)], [(np.zeros((0, 4)), np.zeros((0, 17, 3)))])
        self.assertEqual((row["matched_share"], row["extra_people"]), (0.0, -1))

    def test_labels(self):
        self.assertEqual(deploy_eval.label("lite-court", 960, "openvino", True), "lite-court-960-openvino-int8")


class MaxAgreementTests(unittest.TestCase):
    def test_compare_uses_only_shots_in_both(self):
        from app.pose import max_eval
        row = max_eval.compare({"a": 10.0, "b": 20.0, "c": 30.0, "d": 5.0}, {"a": 12.0, "b": 22.0, "c": 33.0, "e": 1.0})
        self.assertEqual(row["shots"], 3)
        self.assertAlmostEqual(row["spearman"], 1.0)
        self.assertAlmostEqual(row["mean_difference"], -7 / 3)
        self.assertAlmostEqual(row["mean_absolute_difference"], 7 / 3)

    def test_the_rule_needs_both_scorers(self):
        from app.pose import max_eval
        self.assertTrue(max_eval.decide({"v1-upper": {"spearman": 0.95}, "deep": {"spearman": 0.9}}))
        self.assertFalse(max_eval.decide({"v1-upper": {"spearman": 0.95}, "deep": {"spearman": 0.89}}))
        self.assertFalse(max_eval.decide({"v1-upper": {"spearman": None}, "deep": {"spearman": 0.99}}))


class BenchmarkTests(unittest.TestCase):
    def test_synthetic_windows_look_like_shots(self):
        windows = tool("benchmark_laptop").synthetic_windows(12)
        self.assertEqual(windows.shape, (12, 48, 17, 3))
        self.assertTrue(np.isfinite(windows).all())

    def test_the_motionbert_export_is_where_the_app_looks(self):
        self.assertEqual(deploy.MOTIONBERT_ONNX.parent, deploy.EXPORTS)


if __name__ == "__main__":
    unittest.main()
