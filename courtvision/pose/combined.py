"""Task 10e: can a combination of models beat B2? Runs each part and collects the results.

- known-hand: what using the known shooting hand changed in the own windows, and B2's own-footage numbers before and
  after. Run after ``datasets --own-only``, ``unlabelled --sequences-only`` and ``app.pose.score_eval``.
- layers: frozen MotionBERT's block outputs, pooled as in task 10d, on the standard protocol and the view shift.
- own-baselines: the task 10d MotionBERT scorers on the own windows with the known hand.
- layer: one block on its own, on leave-one-fault-type-out, the full view shift and own footage.
- fusion: B2 + a frozen MotionBERT scorer, equal and validation weights, on all 4 evaluations.
- own-fold-b2: own footage against B2 as a mean of 5 fold models, like for like with the fold-model candidates. The
  decision uses live B2, as in task 10d; this shows how much of a gap is that difference.
- paired: a block against B2 shot by shot, per player, and with players resampled too: a mean over 5 players can rest on one.

Usage: python -m courtvision.pose.combined known-hand | layers | own-baselines
       python -m courtvision.pose.combined layer --variant mb-frozen-block1
       python -m courtvision.pose.combined fusion --pair mb-frozen-block1 pooled
       python -m courtvision.pose.combined paired --variant mb-frozen-block1
"""
import argparse
import json

import numpy as np
import pandas as pd
from dataclasses import replace

from courtvision.pose import baselines, datasets, evaluate, fusion, generalisation, live, motionbert, score_diagnosis
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/combined_models.json"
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


def run_fusion(name, kind, log=flushed):
    spl = evaluate.load_spl()
    pair = fusion.Pair(name, kind)
    for mode in ("weighted", "equal"):                 # the weight search computes what the equal variant needs
        on_spl(fusion.FusionScorer(pair, mode, spl), log)
        log(f"FUSION {name} {kind} {mode}: SPL done")
    for mode in ("weighted", "equal"):
        on_views(f"fusion:{name}:{kind}:{mode}", log, spl)
        log(f"FUSION {name} {kind} {mode}: views done")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["known-hand", "layers", "layer", "own-baselines", "fusion", "paired", "own-fold-b2"])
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
    else:
        {"known-hand": known_hand, "layers": layers, "own-baselines": own_baselines}[args.command]()


if __name__ == "__main__":
    main()
