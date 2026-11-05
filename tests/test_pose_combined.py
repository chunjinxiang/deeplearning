"""Tests for task 10e: fusion arithmetic, rendering and the two view scores."""
import unittest

import numpy as np

from courtvision.pose import combined, evaluate, fusion, motionbert, preprocess, project, viewaug


def skeleton(rng, tilt=0.0):
    """A 3D window in feet [48, 17, 3], facing +y, standing about the origin: hips, shoulders and limbs apart."""
    base = np.array([[0, 0.3, 5.6], [0.1, 0.3, 5.7], [-0.1, 0.3, 5.7], [0.2, 0.2, 5.6], [-0.2, 0.2, 5.6], [0.7, 0, 4.8],
                     [-0.7, 0, 4.8], [0.9, 0.4, 3.8], [-0.9, 0.4, 3.8], [0.8, 0.9, 3.2], [-0.8, 0.9, 3.2], [0.4, 0, 3.0],
                     [-0.4, 0, 3.0], [0.4, 0.3, 1.6], [-0.4, 0.3, 1.6], [0.4, 0, 0.1], [-0.4, 0, 0.1]], float)
    motion = 0.15 * np.sin(np.linspace(0, 3, 48))[:, None, None] * rng.normal(size=(1, 17, 3))
    return base[None] + motion


class PairedTests(unittest.TestCase):
    def fold(self, rng, gap):
        clean = rng.normal(size=60)
        faulted = rng.normal(loc=gap, size=60)
        return evaluate.FoldScores("p", np.stack([clean, faulted], axis=1), [("f", 1.0)], np.zeros(60, bool), np.array([], bool))

    def test_one_player_carrying_the_gain_shows_up(self):
        rng = np.random.default_rng(0)
        players = ["a", "b", "c", "d", "e"]
        baseline = {(p, "x"): self.fold(rng, 1.0) for p in players}
        model = {(p, "x"): evaluate.FoldScores("p", baseline[(p, "x")].matrix.copy(), [("f", 1.0)], np.zeros(60, bool), np.array([], bool))
                 for p in players}
        model[("c", "x")].matrix[:, 1] += 3.0
        out = combined.paired_summary(model, baseline, n_bootstrap=50)
        self.assertEqual(out["largest_gain_player"], "c")
        self.assertAlmostEqual(out["difference_without_it"], 0.0)
        self.assertGreater(out["difference"], 0.02)
        self.assertLessEqual(out["ci_shots_and_players"][0], 0.0 + 1e-9)        # resampling players can leave "c" out


class FusionTests(unittest.TestCase):
    def test_z_scores_use_the_mean_and_sd_of_the_leave_one_out_distances(self):
        loo = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(fusion.z_scores(4.0, loo)), 2.0)

    def test_the_sd_is_floored_so_a_tight_enrolment_cannot_blow_up(self):
        self.assertAlmostEqual(float(fusion.z_scores(3.0, np.array([2.0, 2.0, 2.0]))), 50.0)

    def test_fused_weights_b2_first(self):
        self.assertEqual(float(fusion.fused(2.0, 4.0, 1.0)), 2.0)
        self.assertEqual(float(fusion.fused(2.0, 4.0, 0.0)), 4.0)
        self.assertEqual(float(fusion.fused(2.0, 4.0, 0.5)), 3.0)

    def test_the_weight_is_the_best_on_validation_and_ties_go_near_equal(self):
        self.assertEqual(fusion.choose_weight(lambda w: -abs(w - 0.3))[0], 0.3)
        self.assertEqual(fusion.choose_weight(lambda w: 1.0)[0], 0.5)


class RenderTests(unittest.TestCase):
    def window(self, seed=0):
        points = skeleton(np.random.default_rng(seed))
        camera = project.Camera(yaw=0.0, pitch=0.0, distance=9.0, height=1.5)
        return points, project.virtual_view(points, camera)

    def lifted_truth(self, points):
        """What a perfect lift gives: root-relative H36M, x right, y up, depth away, in the window's torso units."""
        camera_view = project.project(points, project.Camera(0.0, 0.0, 200.0, 1.5))
        _, torso = preprocess.normalise_2d(camera_view)
        h36m = motionbert.coco_to_h36m_3d(points)
        relative = h36m - h36m[:, motionbert.ROOT_JOINT:motionbert.ROOT_JOINT + 1]
        scale = 1 / (torso * 200 / project.FEET_TO_METRES)
        return np.stack([relative[..., 0], relative[..., 2], relative[..., 1]], axis=-1)[None] * scale

    def test_no_turn_returns_the_reference(self):
        points, window = self.window()
        out = viewaug.render(window[None], self.lifted_truth(points), 0.0)[0]
        np.testing.assert_allclose(out[..., :2], window[..., :2], atol=1e-6)

    def test_a_turned_render_is_close_to_the_true_view_and_closer_than_no_render(self):
        points, window = self.window(1)
        for yaw in (30.0, -30.0):
            camera = project.Camera(yaw=yaw, pitch=0.0, distance=9.0, height=1.5)
            truth = project.virtual_view(points, camera)
            out = viewaug.render(window[None], self.lifted_truth(points), yaw)[0]
            rendered = np.abs(out[..., :2] - truth[..., :2]).mean()
            unrendered = np.abs(window[..., :2] - truth[..., :2]).mean()
            self.assertLess(rendered, unrendered / 3, yaw)

    def test_the_other_sign_of_turn_is_much_worse(self):
        points, window = self.window(2)
        truth = project.virtual_view(points, project.Camera(yaw=30.0, pitch=0.0, distance=9.0, height=1.5))
        right = viewaug.render(window[None], self.lifted_truth(points), 30.0)[0]
        wrong = viewaug.render(window[None], self.lifted_truth(points), -30.0)[0]
        self.assertLess(np.abs(right[..., :2] - truth[..., :2]).mean(), np.abs(wrong[..., :2] - truth[..., :2]).mean())

    def test_missing_joints_stay_missing(self):
        points, window = self.window(3)
        window = window.copy()
        window[10:12, 9, :2] = np.nan
        window[10:12, 9, 2] = 0.0
        out = viewaug.render(window[None], self.lifted_truth(points), 20.0)[0]
        self.assertTrue(np.isnan(out[10:12, 9, :2]).all())
        self.assertTrue(np.isfinite(out[20, 9, :2]).all())

    def test_a_grid_holds_every_yaw_at_every_pitch(self):
        self.assertEqual(len(viewaug.view_grid()), 13)
        self.assertEqual(len(viewaug.view_grid((-10.0, 0.0, 10.0))), 39)


class TrueLiftTests(unittest.TestCase):
    def test_root_depth_is_only_kept_when_asked(self):
        window = skeleton(np.random.default_rng(4))[None]
        window[0, :, :, 1] += np.linspace(0, 1, 48)[:, None]                    # the shooter walks forward
        without, with_root = viewaug.true_lift(window), viewaug.true_lift(window, root_depth=True)
        self.assertAlmostEqual(float(np.abs(without[0, :, 0]).max()), 0.0, places=5)
        self.assertGreater(float(with_root[0, 47, 0, 2] - with_root[0, 0, 0, 2]), 0.9)


class FakePCA:
    explained_variance_ = np.array([100.0, 1.0])


class FakeB2:
    pca = FakePCA()

    def project(self, sequences):
        return np.asarray(sequences, float)


class ScoreTests(unittest.TestCase):
    def views(self):
        """2 views of 2 references, in a whitened space: the second axis is small but looks large once whitened."""
        views = viewaug.Views.__new__(viewaug.Views)
        views.b2, views.live, views.key, views.memo = FakeB2(), True, "k", {}
        embedded = np.array([[[0.0, 0.0], [0.0, 2.0]], [[0.5, 3.0], [0.5, 5.0]]])
        views.memo[("views", "k", viewaug.dense.array_key(np.zeros(1)))] = embedded, embedded.mean(axis=1), np.stack([np.eye(2)] * 2)
        return views

    def test_scores_read_the_view_their_mode_picks(self):
        views = self.views()
        queries, references = np.array([[0.4, 2.0]]), np.zeros(1)
        distances, whitened, unwhitened = views.matrix(queries, references)
        self.assertEqual(int(whitened[0]), 0)
        self.assertEqual(int(unwhitened[0]), 1)                                 # the large axis decides once unwhitened
        for mode, expected in (("nearest", distances[0, 0]), ("nearest-raw", distances[0, 1]), ("min", distances[0].min())):
            scorer = viewaug.ViewAugmented.__new__(viewaug.ViewAugmented)
            scorer.views, scorer.mode = views, mode
            self.assertAlmostEqual(float(scorer.score(queries, references)[0]), float(expected))

    def test_the_nearest_view_is_the_one_with_the_smallest_mean_distance(self):
        embedded = np.array([[[0.0, 0.0], [0.0, 2.0]], [[5.0, 0.0], [5.0, 2.0]]])
        queries = np.array([[0.5, 1.0], [4.0, 1.0]])
        np.testing.assert_array_equal(viewaug.nearest_view(queries, embedded), [0, 1])

    def test_distance_matrix_is_per_query_and_view(self):
        means = np.array([[0.0, 0.0], [3.0, 4.0]])
        precision = np.stack([np.eye(2), np.eye(2)])
        out = viewaug.distance_matrix(np.array([[0.0, 0.0]]), means, precision)
        np.testing.assert_allclose(out, [[0.0, 5.0]])

    def test_turned_follows_the_camera_definition(self):
        lifted = np.array([[[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]])                  # one on the right, one further away
        across, _ = viewaug.turned(lifted, np.array([90.0]))
        np.testing.assert_allclose(across[0, 0], [0.0, 1.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
