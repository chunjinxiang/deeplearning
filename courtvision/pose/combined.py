"""Task 10e: can a combination of models beat B2? Runs each part and collects the results.

- known-hand: what using the known shooting hand changed in the own windows, and B2's own-footage numbers before and
  after. Run after ``datasets --own-only``, ``unlabelled --sequences-only`` and ``app.pose.score_eval``.
- layers: frozen MotionBERT's block outputs, pooled as in task 10d, on the standard protocol and the view shift.
- own-baselines: the task 10d MotionBERT scorers on the own windows with the known hand.
- render-check: rendered references against the true SPL view at each turn, with MotionBERT's 3D and with the true 3D.
- layer: one block on its own, on leave-one-fault-type-out, the full view shift and own footage.
- fusion: B2 + a frozen MotionBERT scorer, equal and validation weights, on all 4 evaluations.
- own-fold-b2: own footage against B2 as a mean of 5 fold models, like for like with the fold-model candidates. The
  decision uses live B2, as in task 10d; this shows how much of a gap is that difference.
- pitch: the view grid with 3 pitches, on the view shift and own footage.
- plot: the view-shift figure, B2 and MotionBERT against the combined models.
- paired: a block against B2 shot by shot, per player, and with players resampled too: a mean over 5 players can rest on one.
- views: view-augmented enrolment, all 3 scores, literal and aligned, on all 4 evaluations, plus the oracle
  (views from the true 3D, view shift only) and the absorption and picked-view checks.

Usage: python -m courtvision.pose.combined known-hand | layers | own-baselines | render-check | views
       python -m courtvision.pose.combined layer --variant mb-frozen-block1
       python -m courtvision.pose.combined fusion --pair mb-frozen-block1 pooled
       python -m courtvision.pose.combined paired --variant mb-frozen-block1
"""
import argparse
import json

import numpy as np
import pandas as pd
from dataclasses import replace

from courtvision.pose import baselines, datasets, evaluate, fusion, generalisation, live, motionbert, score_diagnosis, viewaug
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/combined_models.json"
FIGURE = ROOT / "outputs/pose/figures/combined_view_shift.png"
SCORE_EVAL_BEFORE = ROOT / "outputs/pose/results/live_score_eval_wristrule.json"
LAYERS = tuple(range(1, motionbert.LITE["depth"] + 1))
LAYER_ANGLES = (20, 30, 45)


def load_results():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save_results(results):
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


def rounded_fault_rows(players):
    """{player: {fault|level: paired score drop and AUC}} from a ``live_score_eval`` result."""
    return {name: {"later_shots": row["scores"]["spread"]["shots"], "median_score": row["scores"]["spread"]["median"],
                   "faults": {key: {"paired_drop": value["paired_drop"], "auc": value["auc"]}
                              for key, value in row["faults"].items()}}
            for name, row in players.items()}


def window_changes():
    """Per adaptation shot: the release frame under the wrist rule and with the known hand."""
    old, old_meta = datasets.load("own_2d_wristrule")
    new, new_meta = datasets.load("own_2d")
    _, table = score_diagnosis.own_shots()
    adaptation = set(table.shot_uid)
    old_frames = old_meta.set_index("shot_uid").release_frame
    new_frames = new_meta.set_index("shot_uid").release_frame
    shared = old_frames.index.intersection(new_frames.index)
    shift = (new_frames[shared] - old_frames[shared]).rename("frames")
    used = shift[shift.index.isin(adaptation)]
    moved = used[used != 0]
    players = old_meta.set_index("shot_uid").player_id
    return {"adaptation_shots": int(len(adaptation)), "shots_with_a_new_release": int(len(moved)),
            "shift_frames": {"median": float(moved.median()) if len(moved) else 0.0, "smallest": float(moved.min()) if len(moved) else 0.0,
                             "largest": float(moved.max()) if len(moved) else 0.0},
            "by_player": {str(k): int(v) for k, v in players[moved.index].value_counts().items()},
            "lost_shots": sorted(set(old_frames.index) - set(new_frames.index)),
            "gained_shots": sorted(set(new_frames.index) - set(old_frames.index)),
            "lost_adaptation_shots": sorted((set(old_frames.index) - set(new_frames.index)) & adaptation)}


def known_hand(log=print):
    groups = generalisation.own_groups()
    distances = generalisation.own_distances([live.final_b2()], groups)
    saved = json.loads(generalisation.RESULTS_JSON.read_text(encoding="utf-8"))["own_footage"]["mb-frozen:3d"]["b2"]
    before = json.loads(SCORE_EVAL_BEFORE.read_text(encoding="utf-8"))["players"]
    after = json.loads((ROOT / "data/pose/live_score_eval.json").read_text(encoding="utf-8"))["players"]
    report = generalisation.own_report(distances)
    result = {"windows": window_changes(),
              "b2_own_footage": {"before": {"mean_auc": saved["mean_auc"], "players": {k: {"r": v["r"], "mean_auc": v["mean_auc"]}
                                                                                       for k, v in saved["players"].items()}},
                                 "after": {"mean_auc": generalisation.mean_auc(distances),
                                           "players": {k: {"r": v["r"], "mean_auc": v["mean_auc"]} for k, v in report.items()},
                                           "later_shots": {name: int(len(later)) for name, _, later in groups}}},
              "score_eval": {"before": rounded_fault_rows(before), "after": rounded_fault_rows(after)}}
    results = load_results()
    results["known_hand"] = result
    save_results(results)
    log(json.dumps({key: result["windows"][key] for key in ("adaptation_shots", "shots_with_a_new_release", "shift_frames", "by_player",
                                                           "lost_adaptation_shots")}))
    log(pd.DataFrame({"before": {k: v["mean_auc"] for k, v in result["b2_own_footage"]["before"]["players"].items()},
                      "after": {k: v["mean_auc"] for k, v in result["b2_own_footage"]["after"]["players"].items()},
                      "r before": {k: v["r"] for k, v in result["b2_own_footage"]["before"]["players"].items()},
                      "r after": {k: v["r"] for k, v in result["b2_own_footage"]["after"]["players"].items()}}).round(3).to_string())
    log(f"mean AUC {result['b2_own_footage']['before']['mean_auc']:.4f} -> {result['b2_own_footage']['after']['mean_auc']:.4f}")
    return result


def flushed(message):
    print(message, flush=True)


def layers(log=flushed):
    """Each block on the standard protocol and the view shift; a finished block is saved and skipped on a restart."""
    spl = evaluate.load_spl()
    for block in LAYERS:
        name, results = f"mb-frozen-block{block}", load_results()
        if name in results.get("layers", {}):
            continue
        evaluate.evaluate(motionbert.PooledScorer(name), ks=(10,), log=log)
        shift = generalisation.view_shift(f"{name}:pooled", LAYER_ANGLES, spl, log)
        results = load_results()
        results.setdefault("layers", {})[name] = {"view_shift": shift}
        save_results(results)
        log(f"LAYER {name} done")


ARM_JOINTS = (5, 6, 7, 8, 9, 10)                # shoulders, elbows, wrists


def depth_check(lifted, truth):
    """How far MotionBERT's depth is from the truth, root-relative, torso lengths."""
    wrist = motionbert.H36M_NAMES.index("right wrist")
    return {"correlation": float(np.corrcoef(lifted[..., 2].ravel(), truth[..., 2].ravel())[0, 1]),
            "rms_true": float(np.sqrt((truth[..., 2] ** 2).mean())), "rms_lifted": float(np.sqrt((lifted[..., 2] ** 2).mean())),
            "rms_difference": float(np.sqrt(((lifted[..., 2] - truth[..., 2]) ** 2).mean())),
            "right_wrist_true": float(truth[:, :, wrist, 2].mean()), "right_wrist_lifted": float(lifted[:, :, wrist, 2].mean())}


def render_check(angles=(10, 20, 30, 45, 60), log=flushed):
    """Mean joint error against the true view at each turn, torso lengths: not rendered, rendered from MotionBERT's 3D,
    from the true 3D without the root's depth (as a root-relative model sees it) and with it. Over the 10 references of
    each player, from the camera behind the shooter."""
    spl = evaluate.load_spl()
    sequences, metadata = spl
    backbone = motionbert.MotionBERTTokens("mb-frozen").fit(None, None)
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    rows, all_lifted, all_truth = [], [], []
    for fold in splits["folds"]:
        player = fold["test"][0]
        references = generalisation.shift_protocol(player, 0, spl)
        camera = generalisation.behind_camera(player)
        trials = references.reference_trials[:generalisation.K]
        windows = references.references[:generalisation.K]
        lifted = viewaug.lift(backbone, windows)
        perfect = viewaug.true_lift(sequences[trials])
        with_root = viewaug.true_lift(sequences[trials], root_depth=True)
        all_lifted.append(lifted)
        all_truth.append(perfect)
        for angle in [a for turn in angles for a in (turn, -turn)]:
            truth = np.array([evaluate.view(sequences[i], metadata.loc[i], replace(camera, yaw=float(angle))) for i in trials])
            for label, out in (("not rendered", windows), ("MotionBERT 3D", viewaug.render(windows, lifted, angle)),
                               ("true 3D", viewaug.render(windows, perfect, angle)),
                               ("true 3D + root depth", viewaug.render(windows, with_root, angle))):
                error = np.linalg.norm(out[..., :2] - truth[..., :2], axis=-1)
                rows.append({"player": player, "angle": angle, "render": label, "all joints": float(np.nanmean(error)),
                             "arm joints": float(np.nanmean(error[:, :, list(ARM_JOINTS)]))})
    frame = pd.DataFrame(rows)
    table = frame.groupby(["angle", "render"])[["all joints", "arm joints"]].mean().round(4)
    results = load_results()
    results["render_check"] = {f"{angle}|{render}": row.to_dict() for (angle, render), row in table.iterrows()}
    results["depth_check"] = depth_check(np.concatenate(all_lifted), np.concatenate(all_truth))
    save_results(results)
    log(table.unstack("render").to_string())
    return table


def own_baselines(log=flushed):
    for spec in ("mb-frozen:3d", "mb-frozen:pooled"):
        result = generalisation.own_footage(spec, log=log)
        results = load_results()
        results.setdefault("own_footage", {})[spec] = result
        save_results(results)


def training(fold, spl, cache={}):
    key = fold["fold"]
    if key not in cache:
        cache.clear()
        cache[key] = evaluate.training_data(fold["train"], spl, evaluate.SEED)
    return cache[key]


def on_spl(scorer, log):
    """The standard protocol and leave-one-fault-type-out, for a scorer that keeps its own shared state."""
    evaluate.evaluate(scorer, ks=(10,), log=log)

    def fit(fold, held_out, spl, validation):
        return scorer.fit(*training(fold, spl), validation=validation)

    evaluate.lofo_evaluate(f"{scorer.name}-lofo", fit, log=log)


def on_views(spec, log, spl, key=None):
    """Both directions of the view shift and own footage, for one spec; finished parts are skipped on a restart."""
    key = key or spec
    for section, angles in (("view_shift", generalisation.ANGLES), ("view_shift_opposite", tuple(-a for a in generalisation.ANGLES))):
        if key not in load_results().get(section, {}):
            result = generalisation.view_shift(spec, angles, spl, log)
            results = load_results()
            results.setdefault(section, {})[key] = result
            save_results(results)
    if key not in load_results().get("own_footage", {}):
        result = generalisation.own_footage(spec, log=log)
        results = load_results()
        results.setdefault("own_footage", {})[key] = result
        save_results(results)


def run_layer(name, log=flushed):
    """One block alone, on what ``layers`` left out. Within a fold only the component search changes between runs."""
    spl = evaluate.load_spl()
    scorer, current = motionbert.PooledScorer(name), [None]

    def fit(fold, held_out, spl, validation):
        if current[0] == fold["fold"]:
            return baselines.PCAMahalanobis.fit(scorer, *training(fold, spl), validation=validation)
        current[0] = fold["fold"]
        return scorer.fit(*training(fold, spl), validation=validation)

    evaluate.lofo_evaluate(f"{name}-pooled-lofo", fit, log=log)
    log(f"LAYER {name}: LOFO done")
    on_views(f"{name}:pooled", log, spl)
    log(f"LAYER {name}: views done")


def paired_summary(model, baseline, n_bootstrap=300, seed=evaluate.SEED):
    """Difference in mean AUC of paired ``evaluate.FoldScores`` {(player, cell): scores}: the value, per player, without
    the player with the largest gain, a CI resampling shots within players, and one resampling the players as well."""
    players = list(dict.fromkeys(player for player, _ in model))
    keys = {player: [key for key in model if key[0] == player] for player in players}

    def by_player(rows=None):
        out = {}
        for player in players:
            gaps = [evaluate.fold_metrics(model[key], None if rows is None else rows[key])["mean_auc"]
                    - evaluate.fold_metrics(baseline[key], None if rows is None else rows[key])["mean_auc"] for key in keys[player]]
            out[player] = float(np.mean(gaps))
        return out

    point = by_player()
    rng = np.random.default_rng(seed)
    within, across = [], []
    for _ in range(n_bootstrap):
        rows = {key: rng.integers(0, len(fold.matrix), len(fold.matrix)) for key, fold in model.items()}
        draw = by_player(rows)
        within.append(np.mean(list(draw.values())))
        across.append(np.mean(rng.choice(list(draw.values()), len(players))))
    best = max(point, key=point.get)
    return {"difference": float(np.mean(list(point.values()))), "per_player": point, "largest_gain_player": best,
            "difference_without_it": float(np.mean([v for k, v in point.items() if k != best])),
            "players_above_b2": int(sum(v > 0 for v in point.values())),
            "ci_shots": np.percentile(within, [2.5, 97.5]).tolist(), "ci_shots_and_players": np.percentile(across, [2.5, 97.5]).tolist()}


def run_paired(name, angles=(30, 45, -30, -45), log=flushed):
    spl = evaluate.load_spl()
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
    records = {model: {(r["fold"], r["held_out"]): r for r in evaluate.load_lofo(model)["folds"]}
               for model in (f"{name}-pooled-lofo", "B2-PCA-Mahalanobis")}
    held_out = sorted({key[1] for key in records["B2-PCA-Mahalanobis"]})
    b2, other = baselines.PCAMahalanobis(), motionbert.PooledScorer(name)
    model, baseline = {}, {}
    shift_model, shift_baseline = {angle: {} for angle in angles}, {angle: {} for angle in angles}
    for fold in splits:
        player = fold["test"][0]
        views_, metadata = training(fold, spl)
        validation = evaluate.cached_protocol(fold["validation"][0], "fixed", spl)
        protocol = evaluate.cached_protocol(player, "random", spl)
        other.fit(views_, metadata, validation=validation)
        for kind in held_out:
            restricted = evaluate.restrict(protocol, [kind])
            references = restricted.references[:evaluate.MAX_K]
            for scorer, source, out, label in ((other, f"{name}-pooled-lofo", model, "model"), (b2, "B2-PCA-Mahalanobis", baseline, "B2")):
                scorer.fixed_components = records[source][(fold["fold"], kind)]["components"]     # as in that LOFO run
                baselines.PCAMahalanobis.fit(scorer, views_, metadata)
                out[(player, kind)] = evaluate.arrange(np.asarray(scorer.score(restricted.queries, references), float), restricted.info, (), player)
        other.fixed_components, b2.fixed_components = None, live.FINAL_COMPONENTS
        baselines.PCAMahalanobis.fit(other, views_, metadata, validation=validation)
        baselines.PCAMahalanobis.fit(b2, views_, metadata)
        references = generalisation.shift_protocol(player, 0, spl).references[:generalisation.K]
        for angle in angles:
            shifted = generalisation.shift_protocol(player, angle, spl)
            shift_model[angle][(player, "all")] = evaluate.arrange(other.score(shifted.queries, references), shifted.info, (), player)
            shift_baseline[angle][(player, "all")] = evaluate.arrange(b2.score(shifted.queries, references), shifted.info, (), player)
        b2.fixed_components = None
        log(f"paired: fold {fold['fold']} done")
    out = {"lofo_random": paired_summary(model, baseline),
           "view_shift": {str(angle): paired_summary(shift_model[angle], shift_baseline[angle]) for angle in angles}}
    results = load_results()
    results.setdefault("paired", {})[name] = out
    save_results(results)
    log(f"PAIRED {name} done")
    log(json.dumps(out, indent=0)[:1800])
    return out


def own_fold_b2(specs, n_bootstrap=1000, log=flushed):
    """Each candidate against B2 fitted on the same 5 folds, with the paired bootstrap of ``generalisation.own_footage``."""
    spl = evaluate.load_spl()
    groups = generalisation.own_groups()

    def distances(spec):
        parts = [generalisation.own_distances([scorer], groups) for _, scorer in generalisation.fold_scorers(generalisation.builder(spec)[1], spl)]
        return {name: {key: np.concatenate([part[name][key] for part in parts]) for key in parts[0][name]} for name in parts[0]}

    baseline = distances("B2")
    out = {"B2": {"mean_auc": generalisation.mean_auc(baseline),
                  "players": {k: {"r": v["r"], "mean_auc": v["mean_auc"]} for k, v in generalisation.own_report(baseline).items()}}}
    for spec in specs:
        model = distances(spec)
        rng = np.random.default_rng(evaluate.SEED)
        differences = []
        for _ in range(n_bootstrap):
            picks = {name: rng.integers(0, group["clean"].shape[1], group["clean"].shape[1]) for name, group in model.items()}
            differences.append(generalisation.mean_auc(model, picks) - generalisation.mean_auc(baseline, picks))
        out[spec] = {"mean_auc": generalisation.mean_auc(model), "difference": generalisation.mean_auc(model) - out["B2"]["mean_auc"],
                     "ci": np.percentile(differences, [2.5, 97.5]).tolist()}
        log(f"own-fold-b2: {spec} {out[spec]['mean_auc']:.3f} vs {out['B2']['mean_auc']:.3f}, CI {np.round(out[spec]['ci'], 3)}")
    results = load_results()
    results["own_footage_fold_b2"] = out
    save_results(results)
    log("OWNFOLD done")


def run_pitch(log=flushed):
    spl = evaluate.load_spl()
    for spec in ("viewaug-pitch:nearest", "viewaug-pitch:min"):
        on_views(spec, log, spl)
        log(f"PITCH {spec} done")


def plot(path=FIGURE):
    """Fault AUC against the view shift, each direction of the turn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results, earlier = load_results(), json.loads(generalisation.RESULTS_JSON.read_text(encoding="utf-8"))
    ink, muted, line, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    lines = (("B2", earlier, "B2", "#2a78d6"), ("MotionBERT 3D output", earlier, "mb-frozen:3d", "#eb6834"),
             ("Block 1", results, "mb-frozen-block1:pooled", "#1baf7a"),
             ("B2 + block 1, equal", results, "fusion:mb-frozen-block1:pooled:equal", "#eda100"),
             ("Views, nearest", results, "viewaug:nearest", "#e87ba4"))
    oracle = results["oracle"]["viewaug-oracle:min"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=200, facecolor=surface, sharey=True)
    for axis, section, title in zip(axes, ("view_shift", "view_shift_opposite"), ("Camera turned one way", "Camera turned the other way")):
        ends = []
        for label, source, key, colour in lines:
            rows = source[section][key]
            angles, values = [abs(int(a)) for a in rows], [rows[a]["auc"] for a in rows]
            axis.plot(angles, values, color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor=surface,
                      markeredgewidth=1, label=label)
            ends.append((angles[-1], values[-1]))
        rows = oracle[section]
        angles, values = [abs(int(a)) for a in rows], [rows[a]["auc"] for a in rows]
        axis.plot(angles, values, color=muted, linewidth=1.5, linestyle="--", label="Views from true 3D (limit)")
        ends.append((angles[-1], values[-1]))
        axis.set_title(title, loc="left", color=ink, fontsize=11)
        axis.set_xticks(generalisation.ANGLES)
        axis.set_xlim(-2, 50)
        axis.set_xlabel("degrees between reference and shot cameras", color=muted, fontsize=10)
        axis.set_facecolor(surface)
        axis.grid(axis="y", color=line, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0, labelsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(line)
        axis.ends = ends
    axes[0].set_ylabel("fault AUC", color=muted, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=muted, loc="lower left")
    figure.tight_layout()
    for axis in axes:
        generalisation.label_ends(axis, axis.ends, ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=surface)
    plt.close(figure)


def run_fusion(name, kind, log=flushed):
    spl = evaluate.load_spl()
    pair = fusion.Pair(name, kind)
    for mode in ("weighted", "equal"):                 # the weight search computes what the equal variant needs
        on_spl(fusion.FusionScorer(pair, mode, spl), log)
        log(f"FUSION {name} {kind} {mode}: SPL done")
    for mode in ("weighted", "equal"):
        on_views(f"fusion:{name}:{kind}:{mode}", log, spl)
        log(f"FUSION {name} {kind} {mode}: views done")


def absorption(group, log=flushed):
    """Median distance with views over distance without, clean and per fault, and the median picked yaw of clean shots."""
    spl = evaluate.load_spl()
    views = viewaug.Views(live.FINAL_COMPONENTS, aligned=group.endswith("aligned"))
    rows, picks = [], []
    yaws = np.array(views.grid)[:, 0]
    for angles in (generalisation.ANGLES, tuple(-a for a in generalisation.ANGLES[1:])):
        for fold, _ in generalisation.fold_scorers(lambda: viewaug.ViewAugmented(views, "min"), spl):
            references = generalisation.shift_protocol(fold["test"][0], 0, spl).references[:generalisation.K]
            views.really_fit()
            for angle in angles:
                protocol = generalisation.shift_protocol(fold["test"][0], angle, spl)
                plain = views.b2.score(protocol.queries, references)
                distances, nearest, nearest_raw = views.matrix(protocol.queries, references)
                info = protocol.info.reset_index(drop=True)
                clean = (info.fault == "clean").to_numpy()
                picks.append({"angle": angle, "nearest": float(np.median(yaws[nearest[clean]])),
                              "nearest-raw": float(np.median(yaws[nearest_raw[clean]]))})
                for fault, group_rows in info.groupby("fault"):
                    chosen = group_rows.index.to_numpy()
                    rows.append({"angle": angle, "fault": fault, "nearest": float(np.median(distances[chosen, nearest[chosen]] / plain[chosen])),
                                 "nearest-raw": float(np.median(distances[chosen, nearest_raw[chosen]] / plain[chosen])),
                                 "min": float(np.median(distances[chosen].min(axis=1) / plain[chosen]))})
            log(f"{group}: absorption, fold {fold['fold']} done")
    table = pd.DataFrame(rows).groupby(["angle", "fault"])[["nearest", "nearest-raw", "min"]].mean()
    return {"ratio": {f"{angle}|{fault}": row.to_dict() for (angle, fault), row in table.iterrows()},
            "picked_yaw": {str(k): v for k, v in pd.DataFrame(picks).groupby("angle").mean().to_dict("index").items()}}


def run_views(log=flushed):
    spl = evaluate.load_spl()
    for group in ("viewaug", "viewaug-aligned"):
        views = viewaug.Views(aligned=group.endswith("aligned"))
        for mode in ("nearest", "nearest-raw", "min"):
            on_spl(viewaug.ViewAugmented(views, mode), log)
            log(f"VIEWS {group} {mode}: SPL done")
    for spec in [f"{group}:{mode}" for group in ("viewaug", "viewaug-aligned") for mode in ("nearest", "nearest-raw", "min")]:
        on_views(spec, log, spl)
        log(f"VIEWS {spec}: views done")
    for spec in ("viewaug-oracle:nearest", "viewaug-oracle:nearest-raw", "viewaug-oracle:min"):
        results = load_results()
        if spec not in results.get("oracle", {}):
            result = {"view_shift": generalisation.view_shift(spec, generalisation.ANGLES, spl, log),
                      "view_shift_opposite": generalisation.view_shift(spec, tuple(-a for a in generalisation.ANGLES), spl, log)}
            results = load_results()
            results.setdefault("oracle", {})[spec] = result
            save_results(results)
        log(f"VIEWS {spec}: done")
    for group in ("viewaug", "viewaug-aligned"):
        results = load_results()
        if group not in results.get("absorption", {}):
            result = absorption(group, log)
            results = load_results()
            results.setdefault("absorption", {})[group] = result
            save_results(results)
    log("VIEWS all done")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["known-hand", "layers", "layer", "own-baselines", "render-check", "fusion", "views",
                                            "paired", "own-fold-b2", "pitch", "plot"])
    parser.add_argument("--pair", nargs=2, metavar=("VARIANT", "KIND"), default=("mb-frozen", "3d"))
    parser.add_argument("--variant", default="mb-frozen-block1")
    args = parser.parse_args()
    if args.command == "fusion":
        run_fusion(*args.pair)
    elif args.command == "layer":
        run_layer(args.variant)
    elif args.command == "paired":
        run_paired(args.variant)
    elif args.command == "own-fold-b2":
        own_fold_b2(("mb-frozen-block1:pooled", "fusion:mb-frozen-block1:pooled:equal", "fusion:mb-frozen-block1:pooled:weighted"))
    elif args.command == "pitch":
        run_pitch()
    elif args.command == "plot":
        plot()
    else:
        {"known-hand": known_hand, "layers": layers, "own-baselines": own_baselines, "render-check": render_check,
         "views": run_views}[args.command]()


if __name__ == "__main__":
    main()
