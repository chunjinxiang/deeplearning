"""Task 12b: the replay data. No model, no image and no dataset is needed."""
import ast
import unittest
from pathlib import Path

import numpy as np

from courtvision.pose import generality, generality_eval, generality_train, trackid


def person(**changes):
    keypoints = [0.0] * 51
    keypoints[15:18] = [50.0, 60.0, 2]             # left shoulder, visible
    keypoints[18:21] = [70.0, 60.0, 1]             # right shoulder, occluded
    return {"bbox": [40.0, 50.0, 40.0, 100.0], "keypoints": keypoints, "iscrowd": 0, "num_keypoints": 2, "image_id": 1, **changes}


class CocoLabels(unittest.TestCase):
    def test_box_and_joints(self):
        values = generality.coco_line(person(), 200, 300).split()
        self.assertEqual(len(values), 5 + 51)
        self.assertEqual(values[0], "0")
        self.assertAlmostEqual(float(values[1]), 0.3)
        self.assertAlmostEqual(float(values[2]), 100 / 300, places=5)
        self.assertEqual(values[5 + 15 + 2], "2")
        self.assertEqual(values[5 + 18 + 2], "1")

    def test_crowd_and_empty_box_are_left_out(self):
        self.assertIsNone(generality.coco_line(person(iscrowd=1), 200, 300))
        self.assertIsNone(generality.coco_line(person(bbox=[10.0, 10.0, 0.0, 5.0]), 200, 300))

    def test_a_box_past_the_image_is_cut(self):
        values = generality.coco_line(person(bbox=[-10.0, 50.0, 300.0, 100.0]), 200, 300).split()
        self.assertAlmostEqual(float(values[3]), 1.0)

    def test_a_person_with_no_keypoints_stays_as_a_box(self):
        annotations = {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 300}],
                       "annotations": [person(), person(keypoints=[0] * 51, num_keypoints=0)]}
        self.assertEqual(len(generality.coco_labels(annotations)["a.jpg"]), 2)

    def test_an_image_with_no_keypoints_is_left_out(self):
        annotations = {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 300}], "annotations": [person(keypoints=[0] * 51, num_keypoints=0)]}
        self.assertEqual(generality.coco_labels(annotations), {})


class KeypointsOnly(unittest.TestCase):
    def test_a_person_with_a_joint_counts(self):
        self.assertTrue(generality.has_keypoints(generality.coco_line(person(), 200, 300)))

    def test_a_box_with_no_joints_does_not(self):
        self.assertFalse(generality.has_keypoints(generality.coco_line(person(keypoints=[0] * 51, num_keypoints=0), 200, 300)))


class Splits(unittest.TestCase):
    def test_game_of_a_clip(self):
        self.assertEqual(generality.game_of("3p1_v108_001141_x264.mp4"), "v108")

    def test_each_game_is_on_one_side(self):
        games = [f"v{number}" for number in range(51)]
        sides = generality.split_games(games)
        self.assertEqual(set(sides), set(games))
        self.assertEqual(sum(side == "train" for side in sides.values()), 36)
        self.assertEqual(sum(side == "val" for side in sides.values()), 8)
        self.assertEqual(sum(side == "test" for side in sides.values()), 7)

    def test_the_split_does_not_depend_on_order(self):
        games = [f"v{number}" for number in range(20)]
        self.assertEqual(generality.split_games(games), generality.split_games(games[::-1]))

    def test_outdoor_test_video_is_never_used(self):
        self.assertNotIn(trackid.OUTDOOR_VIDEO, generality.outdoor_videos())

    def test_monitor_images_are_a_fixed_draw(self):
        images = [f"{number}.jpg" for number in range(3000)]
        chosen = generality.monitor_images(images)
        self.assertEqual(len(chosen), generality.MONITOR_IMAGES)
        self.assertEqual(chosen, generality.monitor_images(images))


class LockedData(unittest.TestCase):
    def test_locked_files_are_refused(self):
        for path in ("a/IMG_0104_000015.jpg", "a/basket_S4T4_post_0001.jpg", "a/basket_S5T7_post_0001.jpg", "a/1-1.mov", "outputs/pose/session_20261106/x.jpg", "outputs/pose/online/x.jpg"):
            with self.assertRaises(ValueError):
                generality.check_lists([path])

    def test_allowed_files_pass(self):
        generality.check_lists(["a/IMG_0105_000015.jpg", "a/basket_S6T1_post_0001.jpg", "b/images/train2017/000000000036.jpg", "a/3p1_v108_001141_x264_0040.jpg", "a/IMG_3110_000300.jpg"])

    def test_the_module_reads_no_session_or_online_code(self):
        tree = ast.parse(Path(generality.__file__).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
        self.assertFalse(imported & {"session", "online", "adapt_data", "score_diagnosis"})


class Checksums(unittest.TestCase):
    def test_missing_file(self):
        self.assertIsNone(generality.checksums(Path("no/such/file")))

    def test_reads_sha256sum_output(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sha256.txt"
            path.write_text("abc  val2017.zip\ndef *train2017.zip\n", encoding="utf-8")
            self.assertEqual(generality.checksums(path), {"val2017.zip": "abc", "train2017.zip": "def"})


class Layout(unittest.TestCase):
    def test_coco_paths_are_recognised(self):
        self.assertTrue(generality.is_coco("x/images/train2017/000000000036.jpg"))
        self.assertFalse(generality.is_coco("x/images/own_train/IMG_3110_000300.jpg"))

    def test_replay_share_gives_the_epoch_mix(self):
        count = round(6000 * generality.REPLAY_SHARE / (1 - generality.REPLAY_SHARE))
        self.assertAlmostEqual(count / (count + 6000), 0.4)
        self.assertTrue(np.isclose(generality.REPLAY_SHARE, 0.4))


class Sampler(unittest.TestCase):
    def setUp(self):
        self.scene, self.replay = list(range(600)), list(range(600, 5600))
        self.sampler = generality_train.ReplaySampler(self.scene, self.replay)

    def test_about_40_percent_is_replay(self):
        order = list(self.sampler)
        self.assertEqual(len(order), len(self.sampler))
        self.assertAlmostEqual(sum(index >= 600 for index in order) / len(order), 0.4)

    def test_every_scene_image_appears_once(self):
        order = list(self.sampler)
        self.assertEqual(sorted(index for index in order if index < 600), self.scene)

    def test_each_epoch_draws_new_replay_images(self):
        first, second = set(self.sampler) - set(self.scene), set(self.sampler) - set(self.scene)
        self.assertNotEqual(first, second)

    def test_no_image_twice_in_an_epoch(self):
        order = list(self.sampler)
        self.assertEqual(len(order), len(set(order)))

    def test_too_few_replay_images_are_all_used(self):
        self.assertEqual(generality_train.ReplaySampler(list(range(600)), list(range(600, 650))).count, 50)


class M3Recipe(unittest.TestCase):
    """Task 12c: M2's recipe with 60% COCO and half the learning rate, nothing else."""

    def test_m3_epoch_counts_on_the_real_lists(self):
        sampler = generality_train.ReplaySampler(range(20428), range(20428, 20428 + 55599), share=generality_train.M3_SHARE)
        self.assertEqual(sampler.count, 30642)
        order = list(sampler)
        self.assertEqual(len(order), len(set(order)))
        self.assertAlmostEqual(sum(index >= 20428 for index in order) / len(order), 0.6, places=3)

    def test_m2_keeps_its_share_and_trainer(self):
        self.assertIs(generality_train.trainer_for("m2"), generality_train.ReplayTrainer)
        self.assertIs(generality_train.trainer_for("l2"), generality_train.ReplayTrainer)
        self.assertEqual(generality_train.ReplayTrainer.share, 0.4)
        self.assertFalse(generality_train.ReplayTrainer.resume_draws)
        self.assertEqual(generality_train.trainer_for("m3").share, 0.6)

    def test_m3_differs_from_m2_only_in_the_optimizer_settings(self):
        m2, m3 = generality_train.train_args("m2"), generality_train.train_args("m3")
        self.assertEqual({k: v for k, v in m3.items() if m2.get(k) != v}, {"optimizer": "MuSGD", "lr0": 0.005, "warmup_bias_lr": 0.0, "name": "generality-m3-960"})
        self.assertNotIn("momentum", m3)
        self.assertEqual((m3["imgsz"], m3["epochs"], m3["batch"], m3["patience"], m3["seed"]), (960, 50, 12, 15, 0))
        self.assertEqual(generality_train.MODELS["m3"], generality_train.MODELS["m2"])

    def test_m2_args_are_task_12b_s(self):
        self.assertNotIn("optimizer", generality_train.train_args("m2"))
        self.assertNotIn("lr0", generality_train.train_args("m2"))

    def test_resumed_draws_match_an_uninterrupted_run(self):
        # Uninterrupted: draw = epoch before mosaic closes (epoch 40 of 50), epoch + 1 after (a prefetched draw is discarded at the reset).
        self.assertEqual(generality_train.draw_key(7, 50, 10), 7)
        self.assertEqual(generality_train.draw_key(39, 50, 10), 39)
        self.assertEqual(generality_train.draw_key(40, 50, 10), 41)
        self.assertEqual(generality_train.draw_key(49, 50, 10), 50)

    def test_the_same_draw_number_gives_the_same_images(self):
        a = generality_train.ReplaySampler(range(100), range(100, 1000), share=0.6)
        b = generality_train.ReplaySampler(range(100), range(100, 1000), share=0.6)
        list(a), list(a)
        b.epoch = 2
        self.assertEqual(list(a), list(b))


def paired(difference, low, high):
    return {"difference": difference, "ci_blocks": [low, high]}


class Rules(unittest.TestCase):
    def lite(self, **changes):
        values = {"coco": 0.45, "stock_coco": 0.46, "outdoor": paired(0.0, -0.01, 0.01), "drone_pck": paired(0.2, 0.15, 0.25), "drone_found": paired(0.3, 0.25, 0.35), "recall": 13.0, "lite_recall": 13.0, "fps": 30.0}
        return generality_eval.lite_rule(**{**values, **changes})

    def test_lite_passes(self):
        self.assertTrue(self.lite()["qualifies"])

    def test_lite_coco_bar_is_inclusive_of_the_loss(self):
        self.assertTrue(self.lite(coco=0.431)["coco_passes"])
        self.assertFalse(self.lite(coco=0.42)["qualifies"])

    def test_lite_outdoor_fails_only_when_entirely_below_0(self):
        self.assertTrue(self.lite(outdoor=paired(-0.05, -0.1, 0.0))["outdoor_passes"])
        self.assertFalse(self.lite(outdoor=paired(-0.05, -0.1, -0.01))["qualifies"])

    def test_lite_drone_needs_both_clearly_above(self):
        self.assertFalse(self.lite(drone_pck=paired(0.01, -0.01, 0.03))["qualifies"])
        self.assertFalse(self.lite(drone_found=paired(0.01, -0.01, 0.03))["qualifies"])

    def test_lite_replay_needs_recall_and_speed(self):
        self.assertFalse(self.lite(recall=12.0)["qualifies"])
        self.assertFalse(self.lite(fps=24.9)["qualifies"])

    def test_accurate_needs_a_clear_outdoor_gain(self):
        self.assertTrue(generality_eval.accurate_rule(0.6, 0.6, paired(0.02, 0.01, 0.03))["qualifies"])
        self.assertFalse(generality_eval.accurate_rule(0.6, 0.6, paired(0.02, -0.01, 0.05))["qualifies"])
        self.assertFalse(generality_eval.accurate_rule(0.56, 0.6, paired(0.02, 0.01, 0.03))["qualifies"])

    def test_replay_row_takes_the_median_of_clicks(self):
        runs = {"a": {"label": "x", "mode": "click", "matched": 13, "processed_fps": 30.0}, "b": {"label": "x", "mode": "click", "matched": 15, "processed_fps": 29.0},
                "c": {"label": "x", "mode": "click", "matched": 14, "processed_fps": 31.0}, "d": {"label": "x", "mode": "auto", "matched": 1, "processed_fps": 1.0}}
        self.assertEqual(generality_eval.replay_row(runs, "x"), (14.0, 30.0))

    def test_task_12_results_are_left_alone(self):
        original = generality_eval.distill.RESULTS_JSON
        with generality_eval.results_here():
            self.assertEqual(generality_eval.distill.RESULTS_JSON, generality_eval.RESULTS_JSON)
        self.assertEqual(generality_eval.distill.RESULTS_JSON, original)


if __name__ == "__main__":
    unittest.main()
