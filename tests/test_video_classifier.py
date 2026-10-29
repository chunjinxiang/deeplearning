"""CPU checks for split isolation, labels and classifier inputs. No training."""
import unittest
from pathlib import Path
import numpy as np
import torch
from courtvision.video_classifier import classification_metrics, make_head
from scripts.prepare_basketball51 import game_splits, parse_name, LABELS, deduplicate_and_group


class VideoClassifierTests(unittest.TestCase):
    def test_source_label_mapping(self):
        for category in ("2p", "3p", "ft", "mp"):
            self.assertEqual(LABELS[category+"0"], 0)
            self.assertEqual(LABELS[category+"1"], 1)

    def test_filename_supplies_game_and_time(self):
        self.assertEqual(parse_name(Path("2p0/2p0_v108_010125_x264.mp4")), ("2p0", "v108", 3685))

    def test_conflicting_annotation_fails(self):
        with self.assertRaises(ValueError):
            parse_name(Path("2p1/2p0_v108_000437_x264.mp4"))

    def test_game_split_stable_and_disjoint(self):
        games = [f"v{x}" for x in range(51)]
        split = game_splits(games)
        self.assertEqual(split, game_splits(reversed(games)))
        self.assertEqual(len(split), 51)
        self.assertEqual(sum(v == "train" for v in split.values()), 31)
        self.assertEqual(sum(v == "val" for v in split.values()), 10)
        self.assertEqual(sum(v == "test" for v in split.values()), 10)

    def test_metrics_preserve_label_order(self):
        result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(result["missed_recall_pct"], 50)
        self.assertEqual(result["made_recall_pct"], 100)
        self.assertEqual(result["balanced_accuracy_pct"], 75)

    def test_duplicate_games_grouped_transitively(self):
        rows = [dict(game_id=g, sha256=h, clip_id=str(i), label=0)
                for i, (g, h) in enumerate([("v1", "a"), ("v2", "a"), ("v2", "b"), ("v3", "b")])]
        kept, excluded, aliases = deduplicate_and_group(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(excluded), 2)
        self.assertEqual(len(set(aliases.values())), 1)

    def test_conflicting_duplicate_labels_quarantined(self):
        rows = [dict(game_id="v1", sha256="same", clip_id=str(i), label=i) for i in (0, 1)]
        kept, excluded, _ = deduplicate_and_group(rows)
        self.assertEqual(kept, [])
        self.assertTrue(all(r["reason"] == "conflicting_outcome" for r in excluded))

    def test_heads_accept_only_visual_features(self):
        torch.set_num_threads(2)
        x = torch.randn(2, 32, 512)
        for kind in ("mlp", "temporal_cnn"):
            head = make_head(kind).eval()
            with torch.no_grad():
                logits = head(x)
            self.assertEqual(tuple(logits.shape), (2, 2))
            self.assertTrue(np.isfinite(logits.numpy()).all())
            self.assertTrue(any(p.requires_grad for p in head.parameters()))


if __name__ == "__main__":
    unittest.main()
