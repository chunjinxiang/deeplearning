"""Task 10d: do MotionBERT's features generalise better than B2's? View shift, own footage, latency.

- View shift (SPL, leave-one-player-out): 10 references from a camera behind the shooter, then clean and faulted
  shots of the same held-out player from a camera turned by each angle (faults on 3D, then projected). Reported:
  the clean relative distance r and the fault AUC per angle. The turn away from the positive side is a secondary
  result. References are always the camera at 0 degrees, as in ``score_diagnosis.behind_camera_shots``, so B2's r
  reproduces task 11c (B2 here has the live model's 160 components).
- Own footage: the ``app.pose.score_eval`` protocol on adaptation shots only: first 10 usable shots enrolled, flagged
  outliers dropped (the same enrolment for every model, from B2), all later shots scored, 2D faults at 4 sizes.
  Fine-tuned models and the PCA behind token scores belong to a fold, and no own player belongs to one, so
  results are the mean over the 5 fold models. B2 is the live model. The CI of the difference from B2 comes from
  resampling the later shots of each player.
- Latency: one 48-frame window on GPU and CPU, median of 50 runs after warm-up.

Usage: python -m courtvision.pose.generalisation view-shift --models mb-frozen:dense mb-masked:dense
       python -m courtvision.pose.generalisation own --model mb-frozen:dense
       python -m courtvision.pose.generalisation latency | plot
"""
import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from courtvision.pose import baselines, datasets, deep_last, dense, evaluate, faults, fusion, live, motionbert, score_diagnosis, upper, viewaug
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/motionbert_generalisation.json"
FIGURE = ROOT / "outputs/pose/figures/motionbert_view_shift.png"
ANGLES = (0, 10, 20, 30, 45)
DECISION_ANGLES = (20, 30, 45)
BOOTSTRAP = 300
OWN_FAULTS = {"elbow_flare": faults.elbow_flare_2d, "short_follow_through": faults.short_follow_through_2d}
K = evaluate.MAX_K


# ---------------------------------------------------------------- models

shared = {}                     # fits and distances that fusion and view variants share within a run


def builder(spec):
    """(label, a function returning an unfitted scorer) from "B2", "v2", "<variant>:<dense|pooled|3d>",
    "fusion:<variant>:<pooled|3d>:<equal|weighted>", "viewaug[-aligned|-oracle|-pitch]:<nearest|nearest-raw|min>" or
    "upper:<a|a-release|b|b-0.6|c|d>"."""
    if spec.startswith("upper:"):
        return spec, upper.maker(spec.split(":")[1], shared, upper.saved_components())
    if spec.startswith("deep:"):
        return spec, deep_last.maker(spec.split(":")[1], shared)
    if spec.startswith("adapt:"):
        from courtvision.pose import adapt_eval                        # adapt_eval imports this module
        return spec, adapt_eval.maker(spec.split(":")[1])
    if spec.startswith("fusion:"):
        _, name, kind, mode = spec.split(":")
        pair = shared.setdefault((name, kind), fusion.Pair(name, kind, live.FINAL_COMPONENTS))
        return spec, lambda: fusion.FusionScorer(pair, mode)
    if spec.startswith("viewaug"):
        group, mode = spec.split(":")
        if group not in shared:
            shared[group] = viewaug.Views(live.FINAL_COMPONENTS, aligned=group.endswith("aligned"),
                                          pitches=viewaug.PITCHES if group.endswith("pitch") else (0.0,),
                                          known=oracle_lifts() if group.endswith("oracle") else None)
        views = shared[group]
        return spec, lambda: viewaug.ViewAugmented(views, mode)
    if spec == "B2":
        return spec, lambda: baselines.PCAMahalanobis(live.FINAL_COMPONENTS)
    if spec == "v2":
        return spec, lambda: dense.v2_scorer("v2-stt-nce0", 0, reuse=True)
    name, kind = spec.split(":")
    return spec, lambda: motionbert.scorers_for(name, 0)[kind]


def fold_scorers(make, spl, skip=()):
    """(fold, fitted scorer) for each leave-one-player-out fold not in ``skip``, one at a time."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    for fold in splits["folds"]:
        if fold["fold"] in skip:
            continue
        views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        validation = evaluate.cached_protocol(fold["validation"][0], "fixed", spl, evaluate.SEED)
        yield fold, make().fit(views, metadata, validation=validation)


# ---------------------------------------------------------------- view shift

def behind_camera(player):
    return replace(evaluate.fixed_camera(player), yaw=0.0, pitch=5.0, distance=9.0)


def oracle_lifts():
    """True 3D, root depth included, for each view-shift reference window: an upper limit for view augmentation."""
    spl = evaluate.load_spl()
    known = {}
    for fold in json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]:
        protocol = shift_protocol(fold["test"][0], 0, spl)
        points = viewaug.true_lift(spl[0][protocol.reference_trials[:K]], root_depth=True)
        for window, lifted in zip(np.asarray(protocol.references[:K], float), points):
            known[dense.array_key(window)] = lifted
    return known


def shift_protocol(player, angle, spl):
    camera = behind_camera(player)
    return evaluate.cached_protocol(player, f"shift{angle:+d}", spl, evaluate.SEED,
                                    cameras=(camera, replace(camera, yaw=float(angle))))


def view_shift(spec, angles=ANGLES, spl=None, log=print):
    """Per angle: clean r (mean over folds) and mean fault AUC with a 95% CI, over all folds."""
    label, make = builder(spec)
    spl = spl or evaluate.load_spl()
    scores, ratios = {angle: [] for angle in angles}, {angle: [] for angle in angles}
    name, settings = "shift-" + label.replace(":", "_"), {"angles": list(angles)}
    saved = evaluate.load_partial(name, settings)
    if saved:
        scores, ratios = saved["scores"], saved["ratios"]
    done = saved["done"] if saved else []
    for fold, scorer in fold_scorers(make, spl, done):
        player = fold["test"][0]
        references = shift_protocol(player, angles[0], spl).references[:K]
        typical = float(np.median(live.leave_one_out_distances(scorer, references)))
        for angle in angles:
            protocol = shift_protocol(player, angle, spl)
            values = scorer.score(protocol.queries, references)
            scores[angle].append(evaluate.arrange(values, protocol.info))
            ratios[angle].append(float(np.median(values[(protocol.info.fault == "clean").to_numpy()])) / typical)
        done.append(fold["fold"])
        evaluate.save_partial(name, settings, scores=scores, ratios=ratios, done=done)
        log(f"{label}: fold {fold['fold']} done")
    out = {}
    for angle in angles:
        summary = evaluate.aggregate(scores[angle], BOOTSTRAP)
        out[str(angle)] = {"r": float(np.mean(ratios[angle])), "per_player_r": ratios[angle], "auc": summary["mean_auc"]["value"],
                           "ci": summary["mean_auc"]["ci"], "fault_auc": {k: v["value"] for k, v in summary["fault_auc"].items()}}
    evaluate.clear_partial(name)
    return out


# ---------------------------------------------------------------- own footage

def own_groups():
    """[(name, enrolment windows, later windows)]: the score_eval protocol, with enrolment outliers flagged by B2."""
    b2 = live.final_b2()
    sequences, table = score_diagnosis.own_shots()
    groups = []
    for key, group in score_diagnosis.players(table).items():
        x = sequences[group.row.to_numpy()]
        kept = np.setdiff1d(np.arange(score_diagnosis.ENROLLED),
                            live.flag_outliers(b2, x[:score_diagnosis.ENROLLED])["flagged"])
        groups.append((score_diagnosis.group_name(key), x[kept], x[score_diagnosis.ENROLLED:]))
    return groups


def fault_windows(later):
    """{(fault, level): faulted later windows} for the 2 faults at 4 sizes."""
    out = {}
    for kind, function in OWN_FAULTS.items():
        for level, magnitude in enumerate(sorted(m for m in faults.MAGNITUDES[kind] if m), start=1):
            out[(kind, level)] = np.array([function(window, magnitude)[0] for window in later])
    return out


def own_distances(scorers, groups):
    """{group: {"typical", "clean", (fault, level)}} of distances [models, shots], per fold model."""
    out = {}
    for name, references, later in groups:
        cases = {"clean": later, **fault_windows(later)}
        out[name] = {"typical": np.array([np.median(live.leave_one_out_distances(s, references)) for s in scorers]),
                     **{key: np.array([s.score(windows, references) for s in scorers]) for key, windows in cases.items()}}
    return out


def mean_auc(distances, picks=None):
    """Mean AUC over players, faults and sizes; AUC per fold model, then averaged."""
    values = []
    for name, group in distances.items():
        chosen = picks[name] if picks else np.arange(group["clean"].shape[1])
        for key, faulted in group.items():
            if key in ("clean", "typical"):
                continue
            values.append(np.mean([evaluate.auc(clean[chosen], fault[chosen]) for clean, fault in zip(group["clean"], faulted)]))
    return float(np.mean(values))


def own_report(distances):
    out = {}
    for name, group in distances.items():
        rows = {"r": float(np.mean(np.median(group["clean"], axis=1) / group["typical"])), "faults": {}}
        for key, faulted in group.items():
            if key in ("clean", "typical"):
                continue
            rows["faults"][f"{key[0]}|{key[1]}"] = {
                "auc": float(np.mean([evaluate.auc(c, f) for c, f in zip(group["clean"], faulted)])),
                "median_ratio": float(np.mean(np.median(faulted / group["clean"], axis=1))),
                "shots_further": float(np.mean(faulted > group["clean"]))}
        rows["mean_auc"] = float(np.mean([v["auc"] for v in rows["faults"].values()]))
        out[name] = rows
    return out


def own_footage(spec, n_bootstrap=1000, log=print):
    """The best variant next to B2 on later own shots, with a paired bootstrap CI of the AUC difference."""
    spl = evaluate.load_spl()
    groups = own_groups()
    baseline = own_distances([live.final_b2()], groups)
    name, settings = "own-" + spec.replace(":", "_"), {"later": [len(later) for _, _, later in groups]}
    saved = evaluate.load_partial(name, settings)
    parts, done = (saved["parts"], saved["done"]) if saved else ([], [])
    if spec.startswith("viewaug"):                     # no MotionBERT PCA per fold: only the views differ from live B2
        group, mode = spec.split(":")
        pitches = viewaug.PITCHES if group.endswith("pitch") else (0.0,)
        views = shared.setdefault(f"{group} live", viewaug.live_views(group.endswith("aligned"), pitches))
        parts = [own_distances([viewaug.ViewAugmented(views, mode).fit(None, None)], groups)]
    else:
        _, make = builder(spec)
        for fold, scorer in fold_scorers(make, spl, done):
            parts.append(own_distances([scorer], groups))
            done.append(fold["fold"])
            evaluate.save_partial(name, settings, parts=parts, done=done)
            log(f"{spec}: own footage, fold {fold['fold']} done")
    model = {group: {key: np.concatenate([part[group][key] for part in parts]) for key in parts[0][group]} for group in parts[0]}
    rng = np.random.default_rng(evaluate.SEED)
    differences = []
    for _ in range(n_bootstrap):
        picks = {name: rng.integers(0, group["clean"].shape[1], group["clean"].shape[1]) for name, group in model.items()}
        differences.append(mean_auc(model, picks) - mean_auc(baseline, picks))
    result = {"model": spec, "b2": {"mean_auc": mean_auc(baseline), "players": own_report(baseline)},
              "best": {"mean_auc": mean_auc(model), "players": own_report(model)},
              "difference": {"value": mean_auc(model) - mean_auc(baseline), "ci": np.percentile(differences, [2.5, 97.5]).tolist()},
              "later_shots": {name: int(len(later)) for name, _, later in groups},
              "note": "B2 is the live model; the other model is the mean of the 5 fold models. Adaptation shots only."}
    evaluate.clear_partial(name)
    log(f"own footage: {spec} {result['best']['mean_auc']:.3f} vs B2 {result['b2']['mean_auc']:.3f}")
    return result


# ---------------------------------------------------------------- latency

def timed(function, device, repeats=50):
    for _ in range(5):
        function()
    samples = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        function()
        if device == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - tic)
    return 1000 * float(np.median(samples))


def latency():
    """Backbone features for one window, in milliseconds, per device, and the adapter on CPU."""
    window = evaluate.cached_protocol("P0001", "random").queries[:1]
    inputs = motionbert.adapt(window)
    out = {}
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        model = motionbert.pretrained(device)
        batch = torch.tensor(inputs, device=device)

        def forward():
            with torch.no_grad():
                model.tokens(batch)

        out[device] = {"backbone_ms": timed(forward, device)}
    out["adapter_ms"] = timed(lambda: motionbert.adapt(window), "cpu")
    out["window"] = "48 frames, batch 1, no autocast"
    return out


# ---------------------------------------------------------------- report

def label_ends(axis, ends, colour, gap=10):
    """Value labels at the line ends, pushed apart by at least ``gap`` points so they stay readable."""
    points_per_pixel = 72 / axis.figure.dpi
    previous = -np.inf
    for x, value in sorted(ends, key=lambda end: end[1]):
        height = axis.transData.transform((x, value))[1] * points_per_pixel
        target = max(height, previous + gap)
        previous = target
        axis.annotate(f"{value:.2f}", (x, value), xytext=(5, target - height), textcoords="offset points", va="center",
                      color=colour, fontsize=8)


def plot(results, path=FIGURE):
    """r (log scale, as v2 reaches 12) and fault AUC against the view shift, one line per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, line, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=200, facecolor=surface)
    titles = ("Clean shots: relative distance r (log scale)", "Fault detection: mean AUC")
    line_ends = []
    for axis, key, title in zip(axes, ("r", "auc"), titles):
        ends = []
        if key == "r":
            axis.set_yscale("log")
            axis.set_yticks([1, 2, 4, 8])
            axis.set_yticklabels(["1", "2", "4", "8"])
            axis.minorticks_off()
        for (label, rows), colour in zip(results["view_shift"].items(), colours):
            angles = [int(a) for a in rows]
            values = [rows[a][key] for a in rows]
            axis.plot(angles, values, color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor=surface,
                      markeredgewidth=1, label=label)
            ends.append((angles[-1], values[-1]))
        line_ends.append(ends)
        axis.set_title(title, loc="left", color=ink, fontsize=11)
        axis.set_xticks(ANGLES)
        axis.set_xlim(-2, 50)
        axis.set_xlabel("degrees between reference and shot cameras", color=muted, fontsize=10)
        axis.set_facecolor(surface)
        axis.grid(axis="y", color=line, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0, labelsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(line)
    axes[1].axhline(0.5, color=muted, linewidth=1)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=muted, loc="upper left")
    figure.tight_layout()
    for axis, ends in zip(axes, line_ends):
        label_ends(axis, ends, ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=surface)
    plt.close(figure)


def load_results():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save_results(results):
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["view-shift", "opposite", "own", "latency", "plot"])
    parser.add_argument("--models", nargs="+", default=["B2", "v2"])
    parser.add_argument("--model", default=None, help="own: the best MotionBERT variant")
    args = parser.parse_args()

    def log(message):
        print(message, flush=True)

    results = load_results()
    if args.command in ("view-shift", "opposite"):
        angles = ANGLES if args.command == "view-shift" else tuple(-a for a in ANGLES)
        spl = evaluate.load_spl()
        key = "view_shift" if args.command == "view-shift" else "view_shift_opposite"
        for spec in args.models:
            results.setdefault(key, {})[spec] = view_shift(spec, angles, spl, log)
            save_results(results)
    elif args.command == "own":
        results.setdefault("own_footage", {})[args.model] = own_footage(args.model, log=log)
        save_results(results)
    elif args.command == "latency":
        results["latency"] = latency()
        save_results(results)
        log(json.dumps(results["latency"], indent=1))
    plot(results)


if __name__ == "__main__":
    main()
