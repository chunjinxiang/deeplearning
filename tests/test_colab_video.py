"""Small CPU/software fixtures only; these are not basketball model results."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from scripts import colab_video, train_video_classifier as runner


class ColabVideoTests(unittest.TestCase):
    def test_completed_seed_is_reused(self):
        torch.set_num_threads(2)
        cfg = dict(models=["mlp", "temporal_cnn"], seeds=[17], frames=4,
                   batch_size=4, learning_rate=.001, weight_decay=.0001,
                   epochs=1, patience=1, label_order=["missed", "made"])
        rows = [dict(split="train" if i < 4 else "val", label=i % 2,
                     clip_id=f"fixture_{i}", game_id="train_game" if i < 4 else "val_game") for i in range(8)]
        x, y = torch.randn(8, 4, 512), torch.tensor([i % 2 for i in range(8)])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(runner, "load_features", return_value=(x, y)), contextlib.redirect_stdout(io.StringIO()):
                runner.train(cfg, rows, "fixture", out, torch.device("cpu"), resume=True)
                paths = list(out.glob("*/best.pt"))
                before = {p.name+str(p.parent): p.read_bytes() for p in paths}
                # A second call must not initialise or train any completed model.
                with patch.object(runner, "make_head", side_effect=AssertionError("Retrained completed seed")):
                    runner.train(cfg, rows, "fixture", out, torch.device("cpu"), resume=True)
                self.assertEqual(before, {p.name+str(p.parent): p.read_bytes() for p in paths})
                self.assertEqual(len(json.loads((out / "validation_summary.json").read_text())), 3)
                # An interrupted seed restarts while the other completed seed stays saved.
                (out / "mlp_seed17/completed.json").unlink()
                runner.train(cfg, rows, "fixture", out, torch.device("cpu"), resume=True)
                self.assertTrue((out / "mlp_seed17/completed.json").exists())

    def test_feature_shard_restores_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            rows = [dict(clip_id="fixture_1"), dict(clip_id="fixture_2")]

            def fake_cache(cfg, block, identity, out, device):
                for row in block:
                    (cache / (row["clip_id"] + ".pt")).write_bytes(b"fixture feature bytes")

            with patch.object(runner, "read_setup", return_value=({}, rows, "fixture", root)), \
                 patch.object(runner, "feature_location", return_value=(cache, "fixture")), \
                 patch.object(torch.cuda, "is_available", return_value=True), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(runner, "cache_features", side_effect=fake_cache) as extract:
                    colab_video.cache_to_drive(root / "config.json", root / "drive")
                    self.assertEqual(extract.call_count, 1)
                for row in rows:
                    (cache / (row["clip_id"] + ".pt")).unlink()
                with patch.object(runner, "cache_features", side_effect=AssertionError("Repeated inference")):
                    colab_video.cache_to_drive(root / "config.json", root / "drive")
                self.assertEqual((cache / "fixture_1.pt").read_bytes(), b"fixture feature bytes")


if __name__ == "__main__":
    unittest.main()
