"""Tests of task 10h's training on real footage: what enters it, what trains, and that frozen layers stay frozen. No footage is read; the
backbone has random weights."""
import ast
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from courtvision.pose import adapt_data, adapt_eval, adapt_train, deep_last, models, motionbert, preprocess, session, train

LOCKED = {"online"}


def small_backbone():
    model = adapt_train.AdaptBackbone.__new__(adapt_train.AdaptBackbone)
    torch.nn.Module.__init__(model)
    model.net = motionbert.DSTformer(**{**motionbert.LITE, "dim_feat": 16, "dim_rep": 32, "depth": 3, "num_heads": 2})
    model.decoder = torch.nn.Sequential(torch.nn.Linear(32, 8), torch.nn.GELU(), torch.nn.Linear(8, 2))
    model.head = torch.nn.Linear(32, 8)
    return model


def windows(n):
    x = np.random.default_rng(0).normal(0, 1, (n, 48, 17, 3))
    x[..., 2] = 1.0
    return x.astype(np.float32)


def table(units):
    rows = []
    for unit, phones in units.items():
        rows += [{"window": f"{unit}-{phone}", "unit": unit, "phone": phone} for phone in phones]
    return pd.DataFrame(rows)


class NothingLockedTests(unittest.TestCase):
    def test_no_training_module_imports_the_online_videos(self):
        for module in (adapt_data, adapt_train, adapt_eval):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names |= {alias.name.split(".")[-1] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    names |= {alias.name for alias in node.names} | {(node.module or "").split(".")[-1]}
            self.assertEqual(names & LOCKED, set(), module.__name__)

    def test_no_online_path_appears_in_them(self):
        for module in (adapt_data, adapt_train, adapt_eval):
            text = Path(module.__file__).read_text(encoding="utf-8")
            self.assertNotIn("videos/online", text)
            self.assertNotIn("outputs/pose/online", text)
            self.assertNotIn("online_", text)

    def test_no_made_or_missed_label_is_read(self):
        for module in (adapt_data, adapt_train):
            text = Path(module.__file__).read_text(encoding="utf-8")
            self.assertNotIn('"made/missed"', text)
            self.assertNotIn(".outcome", text)


class RowTests(unittest.TestCase):
    REVIEW = pd.DataFrame({"shot_id": list("abcdefg"), "recording": ["individual_1"] * 3 + ["4ppl_part1"] * 4, adapt_data.REAL: ["Y", "N", None, None, None, None, None],
                           "ball_attempt": ["Y", "Y", "Y", "Y", "N", "N", "Y"], "ball_rises": ["Y", "Y", "Y", "Y", "Y", "N", "Y"], "merged_into": [None, None, None, None, None, None, "d"],
                           "phone_b_window_start": [1.0, 1.0, 1.0, 1.0, None, 1.0, 1.0]})

    def test_solo_keeps_only_real_shots(self):
        self.assertEqual(adapt_data.training_rows(self.REVIEW).shot_id.tolist(), ["a", "d", "e"])

    def test_a_row_marked_n_never_trains(self):
        self.assertNotIn("b", adapt_data.training_rows(self.REVIEW).shot_id.tolist())

    def test_merged_rows_are_left_out(self):
        self.assertNotIn("g", adapt_data.training_rows(self.REVIEW).shot_id.tolist())

    def test_group_rows_need_a_phone_b_window(self):
        self.assertEqual(adapt_data.group_rows(self.REVIEW).shot_id.tolist(), ["d"])


class WindowTests(unittest.TestCase):
    def test_the_shooter_in_the_box_gives_a_window(self):
        frames = np.arange(0, 100)
        fake = []
        for frame in frames:
            points = np.zeros((1, 17, 3))
            points[..., 2] = 1.0
            points[0, :, 0] = 100 + np.arange(17) * 2
            points[0, :, 1] = 300 + np.arange(17) * 10
            rise = max(0, 40 - abs(frame - 60) * 2)
            points[0, 10, 1] -= rise * 6
            points[0, 8, 1] -= rise * 3
            fake.append((np.array([[80.0, 200.0, 200.0, 500.0]]), points))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.npz"
            session.save_window(path, frames, fake)
            sequence, why = adapt_data.shooter_window(path, [80.0, 200.0, 200.0, 500.0], 60, 30.0, "right")
        self.assertIsNone(why)
        self.assertEqual(sequence.shape, (48, 17, 3))

    def test_nobody_in_the_box_gives_a_reason(self):
        frames = np.arange(0, 40)
        fake = [(np.array([[800.0, 200.0, 900.0, 500.0]]), np.ones((1, 17, 3))) for _ in frames]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.npz"
            session.save_window(path, frames, fake)
            self.assertEqual(adapt_data.shooter_window(path, [0.0, 0.0, 10.0, 10.0], 20, 30.0, "right"), (None, "no track"))


class RealDataTests(unittest.TestCase):
    def data(self, count=40):
        units = {f"s{i}": ("A", "B") if i % 2 else ("A",) for i in range(count)}
        frame = table(units)
        return adapt_train.Real(windows(len(frame)), frame), frame

    def test_both_phones_of_a_shot_stay_on_one_side_of_the_split(self):
        real, frame = self.data()
        held = set(real.held_units)
        self.assertFalse(held & set(real.train_units))
        self.assertEqual(len(real.held_units) + len(real.train_units), frame.unit.nunique())
        self.assertEqual(len(real.held_units), 4)

    def test_a_pair_is_the_two_phones_of_one_shot(self):
        real, frame = self.data()
        for unit, rows in real.views.items():
            self.assertEqual(frame.loc[rows, "unit"].nunique(), 1)
            self.assertEqual(frame.loc[rows, "unit"].iloc[0], unit)

    def test_a_shot_with_one_view_is_not_a_pair(self):
        real, _ = self.data()
        first, second, paired = real.pick(["s0", "s1"], np.random.default_rng(0), 0.0, 0.0)
        self.assertEqual(paired.tolist(), [False, True])
        np.testing.assert_array_equal(first[0], second[0])
        self.assertFalse(np.array_equal(first[1], second[1]))

    def test_held_views_hold_every_phone(self):
        real, frame = self.data()
        self.assertEqual(len(real.held_views()), frame.unit.isin(real.held_units).sum())


class TrainableTests(unittest.TestCase):
    @staticmethod
    def names(model):
        return {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    def test_early_trains_the_embedding_and_blocks_1_and_2(self):
        names = self.names(adapt_train.set_trainable(small_backbone(), "v3-early"))
        self.assertTrue({"net.pos_embed", "net.temp_embed", "net.joints_embed.weight"} <= names)
        self.assertTrue(any(name.startswith("net.blocks_st.1.") for name in names))
        self.assertTrue(any(name.startswith("net.ts_attn.1.") for name in names))
        self.assertFalse(any(name.startswith(("net.blocks_st.2.", "net.blocks_ts.2.", "net.ts_attn.2.", "net.pre_logits", "net.norm", "net.head")) for name in names))

    def test_late_trains_only_the_last_block(self):
        names = self.names(adapt_train.set_trainable(small_backbone(), "v3-late"))
        self.assertTrue(any(name.startswith("net.blocks_ts.2.") for name in names))
        self.assertFalse(any(name.startswith(("net.blocks_st.0.", "net.blocks_st.1.", "net.joints_embed", "net.pos_embed", "net.temp_embed")) for name in names))

    def test_gradients_reach_early_blocks_through_frozen_ones(self):
        model = adapt_train.set_trainable(small_backbone(), "v3-early")
        x = torch.tensor(windows(2))
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        mask[:, :, 3] = True
        _, prediction = model.masked_forward(x, mask)
        train.masked_mse(prediction, x, mask).backward()
        block = model.net.blocks_st[0]
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters()))
        self.assertTrue(all(p.grad is None for p in model.net.blocks_st[2].parameters()))

    def test_one_step_moves_only_what_trains(self):
        model = adapt_train.set_trainable(small_backbone(), "v3-early")
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimiser = torch.optim.AdamW(adapt_train.motionbert_groups(model), lr=1e-3)
        x = torch.tensor(windows(2))
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        mask[:, :, 3] = True
        embedding, prediction = model.masked_forward(x, mask)
        (train.masked_mse(prediction, x, mask) + model.head(embedding).pow(2).mean()).backward()
        optimiser.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                continue
            self.assertTrue(torch.equal(parameter, before[name]), name)
        self.assertFalse(torch.equal(model.net.joints_embed.weight, before["net.joints_embed.weight"]))

    def test_learning_rates_follow_task_10d(self):
        model = adapt_train.set_trainable(small_backbone(), "v3-late")
        groups = adapt_train.motionbert_groups(model)
        self.assertEqual([group["lr"] for group in groups], [1e-5, 1e-4])

    def test_v2_heads_get_the_higher_rate(self):
        groups = adapt_train.v2_groups(models.SpatioTemporalTransformer(width=8, heads=2, hidden=8, depth=1, decoder_depth=1))
        self.assertEqual([group["lr"] for group in groups], [1e-5, 1e-4])
        self.assertEqual(len(groups[0]["params"]) + len(groups[1]["params"]), len(list(models.SpatioTemporalTransformer(width=8, heads=2, hidden=8, depth=1, decoder_depth=1).parameters())))


class FineTuneTests(unittest.TestCase):
    def test_a_short_run_saves_a_model_and_a_log_with_both_losses(self):
        sequences = np.zeros((6, 48, 17, 3))
        rng = np.random.default_rng(0)
        sequences += rng.normal(0, 0.1, sequences.shape)
        metadata = pd.DataFrame({"participant": ["P1"] * 6, "torso_ft": [1.8] * 6, "hip_height_ft": [3.0] * 6})
        frame = table({f"s{i}": ("A", "B") for i in range(10)})
        real = adapt_train.Real(windows(len(frame)), frame)
        config = train.TrainConfig(objective="masked", lambda_nce=0.5, stop_on="recon", amp=False, batch_size=4, epochs=2, warmup_epochs=1)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = models.SpatioTemporalTransformer(width=8, heads=2, hidden=8, depth=1, decoder_depth=1)
            with unittest.mock.patch.object(train.evaluate, "view", lambda sequence, info, camera: windows(1)[0]):
                adapt_train.fine_tune(model, adapt_train.v2_groups, lambda views: views, (sequences, metadata), np.arange(4), np.arange(4, 6), real, folder, device="cpu", config=config, say=lambda message: None)
            log = pd.read_csv(folder / "log.csv")
            self.assertEqual(len(log), 2)
            self.assertTrue({"val_recon_spl", "val_recon_real", "train_ntxent"} <= set(log.columns))
            self.assertTrue((folder / "model.pt").is_file())


class MixTests(unittest.TestCase):
    def test_the_mix_is_half_real(self):
        real = windows(10)
        with unittest.mock.patch.object(adapt_data, "load", return_value=(real, None)):
            out = adapt_eval.mixed(np.ones((30, 48, 17, 3)))
        self.assertEqual(len(out), 20)
        self.assertTrue((out[10:] == 1).all())

    def test_few_spl_views_still_give_equal_numbers(self):
        real = windows(10)
        with unittest.mock.patch.object(adapt_data, "load", return_value=(real, None)):
            self.assertEqual(len(adapt_eval.mixed(np.ones((4, 48, 17, 3)))), 20)

    def test_a_real_changes_nothing_but_the_data(self):
        scorer = adapt_eval.scorer("a-real")
        self.assertEqual(scorer.joints, adapt_eval.upper.UPPER_JOINTS)
        self.assertEqual(scorer.centring, "frame")
        self.assertEqual(scorer.fixed_components, adapt_eval.upper.saved_components()["a"])

    def test_every_scoring_has_a_model(self):
        self.assertEqual(sorted(adapt_eval.SCORINGS["v3-early"]), ["v3-early-b1-all", "v3-early-b1-upper", "v3-early-b2-all", "v3-early-b2-upper"])
        self.assertEqual(adapt_eval.scorer("v3-early-b2-upper").tokens.features.variant.block, 2)
        self.assertTrue(adapt_eval.scorer("v3-early-b2-upper").upper_only)
        self.assertIsNone(adapt_eval.scorer("v3-late-all").tokens.features.variant.block)


class GeometryTests(unittest.TestCase):
    NOTHING = {"degrees": 0.0, "scale": 1.0, "shift": 0, "mirror": False}

    def setUp(self):
        self.window = np.random.default_rng(0).normal(size=(48, 17, 3))

    def test_no_change_leaves_the_window_alone(self):
        np.testing.assert_allclose(adapt_train.geometry(self.window, self.NOTHING), self.window)

    def test_a_quarter_turn(self):
        out = adapt_train.geometry(self.window, {**self.NOTHING, "degrees": 90.0})
        np.testing.assert_allclose(out[..., 0], -self.window[..., 1], atol=1e-9)
        np.testing.assert_allclose(out[..., 1], self.window[..., 0], atol=1e-9)

    def test_scale_leaves_confidence_alone(self):
        out = adapt_train.geometry(self.window, {**self.NOTHING, "scale": 1.1})
        np.testing.assert_allclose(out[..., :2], self.window[..., :2] * 1.1)
        np.testing.assert_allclose(out[..., 2], self.window[..., 2])

    def test_time_jitter_keeps_the_shape_and_repeats_edges(self):
        out = adapt_train.geometry(self.window, {**self.NOTHING, "shift": 2})
        self.assertEqual(out.shape, self.window.shape)
        np.testing.assert_allclose(out[0], self.window[0])
        np.testing.assert_allclose(out[1], self.window[0])
        np.testing.assert_allclose(out[2:], self.window[:-2])

    def test_mirror_is_the_pipeline_mirror(self):
        np.testing.assert_allclose(adapt_train.geometry(self.window, {**self.NOTHING, "mirror": True}), preprocess.mirror(self.window))

    def test_missing_joints_stay_missing(self):
        window = self.window.copy()
        window[3, 5, :2] = np.nan
        out = adapt_train.geometry(window, {"degrees": 7.0, "scale": 1.05, "shift": 0, "mirror": False})
        self.assertTrue(np.isnan(out[3, 5, :2]).all())

    def test_draws_stay_inside_the_settings(self):
        rng = np.random.default_rng(1)
        draws = [adapt_train.geometry_draw(rng) for _ in range(2000)]
        self.assertLessEqual(max(abs(draw["degrees"]) for draw in draws), 10.0)
        self.assertLessEqual(max(abs(draw["scale"] - 1) for draw in draws), 0.1)
        self.assertEqual({draw["shift"] for draw in draws}, {-2, -1, 0, 1, 2})
        self.assertAlmostEqual(np.mean([draw["mirror"] for draw in draws]), 0.5, delta=0.05)

    def test_scale_cannot_reach_motionbert(self):
        window = self.window[None].astype(np.float32)
        scaled = adapt_train.geometry(self.window, {**self.NOTHING, "scale": 1.1})[None]
        np.testing.assert_allclose(adapt_train.motionbert_input(window), adapt_train.motionbert_input(scaled), atol=1e-5)


class GeometricRealTests(unittest.TestCase):
    def setUp(self):
        self.sequences = np.random.default_rng(0).normal(size=(6, 48, 17, 3))
        self.sequences[..., 2] = 1.0
        self.table = pd.DataFrame({"unit": ["a", "a", "b", "b", "c", "d"]})

    def views(self, geometric):
        real = adapt_train.Real(self.sequences, self.table, geometric=geometric)
        return real, real.pick(["a", "b", "c"], np.random.default_rng(5), 0.0, 0.0)

    def test_off_is_exactly_v3_early(self):
        _, first = self.views(False)
        np.testing.assert_allclose(first[0], train.model_input(self.sequences[[0, 2, 4]]))

    def test_both_phones_get_the_same_draw(self):
        real, first = self.views(True)
        draw = adapt_train.geometry_draw(np.random.default_rng([adapt_train.SEED, 2002]))
        np.testing.assert_allclose(first[0][0], train.model_input(adapt_train.geometry(self.sequences[0], draw)[None])[0], atol=1e-5)
        np.testing.assert_allclose(first[1][0], train.model_input(adapt_train.geometry(self.sequences[1], draw)[None])[0], atol=1e-5)

    def test_shots_get_different_draws(self):
        _, first = self.views(True)
        self.assertGreater(np.abs(first[0][0] - train.model_input(self.sequences[[0]])[0]).max(), 1e-3)
        self.assertGreater(np.abs(first[0][1] - train.model_input(self.sequences[[2]])[0]).max(), 1e-3)

    def test_the_other_random_draws_match_v3_early(self):
        plain, augmented = np.random.default_rng(5), np.random.default_rng(5)
        adapt_train.Real(self.sequences, self.table).pick(["a", "b"], plain, 0.01, 0.05)
        adapt_train.Real(self.sequences, self.table, geometric=True).pick(["a", "b"], augmented, 0.01, 0.05)
        self.assertEqual(plain.random(), augmented.random())

    def test_held_out_views_are_not_augmented(self):
        plain, geometric = (adapt_train.Real(self.sequences, self.table, geometric=flag).held_views() for flag in (False, True))
        np.testing.assert_allclose(plain, geometric)

    def test_v3_aug_trains_what_v3_early_trains(self):
        early, aug = (adapt_train.set_trainable(adapt_train.AdaptBackbone(), run) for run in ("v3-early", "v3-aug"))
        self.assertEqual([name for name, p in early.named_parameters() if p.requires_grad], [name for name, p in aug.named_parameters() if p.requires_grad])

    def test_v3_aug_runs_two_folds_and_the_final_model(self):
        self.assertEqual(adapt_train.FOLDS["v3-aug"], ("0", "1", "final"))


class TwoFoldTests(unittest.TestCase):
    def test_the_bar_is_block_1_on_the_same_players(self):
        self.assertTrue(adapt_eval.joins(0.72, 0.75))
        self.assertFalse(adapt_eval.joins(0.719, 0.75))

    def test_the_splits_are_put_back(self):
        original = adapt_eval.datasets.SPLITS
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(adapt_eval, "TWO_FOLD_SPLITS", Path(folder) / "two.json"):
            with adapt_eval.two_folds():
                folds = json.loads(adapt_eval.datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
                self.assertEqual([fold["fold"] for fold in folds], [0, 1])
        self.assertEqual(adapt_eval.datasets.SPLITS, original)

    def test_the_splits_are_put_back_after_a_failure(self):
        original = adapt_eval.datasets.SPLITS
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(adapt_eval, "TWO_FOLD_SPLITS", Path(folder) / "two.json"):
            with self.assertRaises(RuntimeError), adapt_eval.two_folds():
                raise RuntimeError
        self.assertEqual(adapt_eval.datasets.SPLITS, original)

    def test_v3_aug_is_scored_as_v3_early_was(self):
        early, aug = adapt_eval.scorer("v3-early-2p"), adapt_eval.scorer("v3-aug-2p")
        self.assertEqual(aug.upper_only, early.upper_only)
        self.assertEqual(aug.tokens.features.variant, early.tokens.features.variant)
        self.assertEqual(aug.tokens.features.run_name, "v3-aug")
        self.assertEqual(early.tokens.features.run_name, "v3-early")


class CalibrationList(unittest.TestCase):
    def test_every_candidate_and_the_control(self):
        results = {"decision": {"candidates": {"v3-early": "v3-early-b1-upper"}}}
        self.assertEqual(list(adapt_eval.to_calibrate(results, ["v1-upper", "fusion"])), ["v3-early-b1-upper", "a-real", "v1-upper", "fusion"])


class FusionMapping(unittest.TestCase):
    def setUp(self):
        class Fused:
            def fit(self, *_):
                self.fitted = True
                return self

            def score(self, queries, references):
                return np.asarray(queries, float)

        self.inner = Fused()
        self.distance = deep_last.FusionDistance(self.inner)

    def test_positive_and_in_the_same_order(self):
        z = np.array([-3.0, -0.5, 0.0, 2.0, 40.0])
        out = self.distance.fit(None, None).score(z, None)
        self.assertTrue(self.inner.fitted)
        self.assertTrue((out > 0).all())
        self.assertEqual(np.argsort(out).tolist(), np.argsort(z).tolist())

    def test_grows_like_z(self):
        out = self.distance.score(np.array([40.0, 400.0]), None)
        self.assertAlmostEqual(float(out[1] / out[0]), 10.0, places=6)

    def test_stays_finite(self):
        self.assertTrue(np.isfinite(self.distance.score(np.array([-5000.0, 5000.0]), None)).all())

    def test_the_calibration_can_read_its_components(self):
        self.assertIsNone(self.distance.fixed_components)

    def test_only_fusion_is_wrapped(self):
        with unittest.mock.patch.object(deep_last, "maker", return_value=lambda: self.inner):
            self.assertIsInstance(deep_last.mapping_maker("fusion")(), deep_last.FusionDistance)
            self.assertIs(deep_last.mapping_maker("v1-upper")(), self.inner)


if __name__ == "__main__":
    unittest.main()
