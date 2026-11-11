"""Device and backend choices for the live app. No GPU, export or model file is needed."""
import pickle
import unittest
from pathlib import Path
from unittest import mock

import torch

from courtvision.pose import deploy, motionbert


class DeviceTests(unittest.TestCase):
    def choose(self, choice, cuda, mps):
        with mock.patch.object(torch.cuda, "is_available", return_value=cuda), mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
            return deploy.resolve_device(choice)

    def test_auto_takes_cuda_then_mps_then_cpu(self):
        self.assertEqual(self.choose("auto", True, True), "cuda:0")
        self.assertEqual(self.choose("auto", False, True), "mps")
        self.assertEqual(self.choose("auto", False, False), "cpu")
        self.assertEqual(self.choose(None, False, False), "cpu")

    def test_an_explicit_choice_is_kept(self):
        self.assertEqual(self.choose("cpu", True, True), "cpu")
        self.assertEqual(self.choose("cuda", True, False), "cuda:0")
        self.assertEqual(self.choose("cuda:0", True, False), "cuda:0")      # a resolved device can be passed on

    def test_a_missing_device_is_an_error(self):
        with self.assertRaises(ValueError):
            self.choose("cuda", False, True)
        with self.assertRaises(ValueError):
            self.choose("mps", True, False)
        with self.assertRaises(ValueError):
            self.choose("cuda:0", False, False)


class BackendTests(unittest.TestCase):
    def test_export_names(self):
        self.assertEqual(deploy.export_path("yolo11n-pose", 960, "onnx").name, "yolo11n-pose-960.onnx")
        self.assertEqual(deploy.export_path("yolo11n-pose", 640, "openvino", int8=True).name, "yolo11n-pose-640-int8_openvino_model")
        self.assertEqual(deploy.export_path("yolo11m-pose", 1280, "tensorrt").name, "yolo11m-pose-1280.engine")

    def test_torch_needs_no_file(self):
        self.assertEqual(deploy.pose_weights("yolo11n-pose", 960, "torch"), (None, "torch"))

    def test_a_missing_export_falls_back_with_a_warning(self):
        with mock.patch.object(deploy, "EXPORTS", Path("no/such/folder")), self.assertWarnsRegex(UserWarning, "runs on PyTorch"):
            self.assertEqual(deploy.pose_weights("yolo11n-pose", 960, "onnx"), (None, "torch"))

    def test_exports_run_where_they_can(self):
        self.assertEqual(deploy.predict_device("onnx", "cuda:0"), "cpu")
        self.assertEqual(deploy.predict_device("openvino", "cuda:0"), "cpu")
        self.assertEqual(deploy.predict_device("tensorrt", "cuda:0"), "cuda:0")
        with self.assertRaises(ValueError):
            deploy.predict_device("tensorrt", "cpu")


class FrozenFitTests(unittest.TestCase):
    def test_tensors_load_on_the_chosen_device_and_the_loader_is_restored(self):
        original = torch.storage._load_from_bytes
        data = pickle.dumps(torch.ones(3))
        with deploy.tensors_on("cpu"):
            self.assertEqual(pickle.loads(data).device.type, "cpu")
        self.assertIs(torch.storage._load_from_bytes, original)

    def test_motionbert_is_found_inside_a_fusion(self):
        tokens = motionbert.MotionBERTTokens("mb-frozen-block1", 0, device="cpu")
        inner = type("Scorer", (), {"tokens": type("Dense", (), {"features": tokens})()})()
        fusion = type("Fused", (), {"pair": type("Pair", (), {"b2": object(), "other": inner})()})()
        self.assertEqual(deploy.motionbert_parts(fusion), [tokens])

    def test_only_scorers_that_passed_the_check_use_onnx(self):
        self.assertEqual(deploy.ONNX_SCORERS, ("V1 upper + A",))
        tokens = motionbert.MotionBERTTokens("mb-frozen-block1", 0, device="cpu")
        tokens.model = torch.nn.Linear(1, 1)
        with mock.patch.object(deploy.MOTIONBERT_ONNX.__class__, "is_file", return_value=True):
            deploy.place(tokens, "cpu", "onnx", onnx_allowed=False)
        self.assertIsInstance(tokens.model, torch.nn.Linear)

    def test_onnx_is_used_only_when_its_file_exists(self):
        tokens = motionbert.MotionBERTTokens("mb-frozen-block1", 0, device="cpu")
        tokens.model = torch.nn.Linear(1, 1)
        with mock.patch.object(deploy, "MOTIONBERT_ONNX", Path("no/such.onnx")):
            deploy.place(tokens, "cpu", "onnx")
        self.assertIsInstance(tokens.model, torch.nn.Linear)


if __name__ == "__main__":
    unittest.main()
