"""Task 10g: every upper-body variant against B2 and block 1, and the decision rule fixed before any result.

- spl: the standard protocol (fixed and random, k = 10) and leave-one-fault-type-out, then the fixed component counts.
- views: the view-shift test in both directions, 0-45 degrees.
- own: the task 11c protocol on own adaptation shots: first 10 usable shots enrolled, later multi-spot shots scored, 2D elbow flare
  and short follow-through at 4 sizes. No reserved clip and no 6 Nov footage: ``generalisation.own_groups`` reads adaptation shots.
- noise: why the SPL gain of A isn't what it seems. Component counts chosen on noisy validation players (a-noise, b-noise, which
  can't qualify), and SPL random-camera AUC over the non-knee faults with keypoint noise added to the test player's shots.
- calibrate: the 0-100 mapping of the chosen variant, with the procedure B2 used, in data/pose/score_calibration_upper.json.
- decide: a variant becomes the default score if its own-footage AUC beats live B2 by at least 0.05 with the CI of the difference
  above 0, and its SPL random-camera AUC over the non-knee faults is at most 0.02 below B2. If several qualify, the highest
  own-footage AUC wins. Only A, B at 0.8/0.2, C and D are eligible.

The own faults are synthetic changes to the arm in 2D, so removing the legs takes away noise and no signal: this test favours
these variants by construction, and it says nothing about real faults.

Usage: python -m courtvision.pose.upper_eval spl | views | noise | own | decide | calibrate | all
"""
import argparse
import json
from dataclasses import replace

import numpy as np

from courtvision.pose import baselines, combined, evaluate, generalisation, live, upper
from courtvision.pose.shot_index import ROOT

ELIGIBLE = ("a", "b", "c", "d")
LABELS = {"a": "A: upper body", "a-release": "A, centred once at release", "a-noise": "A, components chosen under noise", "b": "B: 0.8 upper + 0.2 lower", "b-0.6": "B: 0.6 upper + 0.4 lower",
          "b-noise": "B 0.8, components chosen under noise", "c": "C: block 1, upper tokens", "d": "D: A + C", "lower": "Lower body only"}
NAMES = {"a": "upper-b2", "a-release": "upper-b2-release", "a-noise": "upper-b2-noise", "b": "upper-weighted-0.8", "b-0.6": "upper-weighted-0.6", "b-noise": "upper-weighted-noise-0.8",
         "c": "mb-frozen-block1-upper-pooled-seed0", "d": "upper-fusion-0.5", "lower": "lower-b2"}
BASELINES = {"B2": "B2-PCA-Mahalanobis", "block 1": "mb-frozen-block1-pooled-seed0"}
LOFO_NAMES = {"B2": "B2-PCA-Mahalanobis", "block 1": "mb-frozen-block1-pooled-lofo"}
KNEE = "reduced_knee_bend"
MIN_GAIN, MAX_LOSS = 0.05, 0.02
OWN_BOOTSTRAP = 1000
ANGLES = (20, 30, 45)
NOISE_LEVELS = (0.0, 0.01, 0.03)


def log(message):
    print(message, flush=True)


def load():
    return json.loads(upper.RESULTS_JSON.read_text(encoding="utf-8")) if upper.RESULTS_JSON.is_file() else {}


def save(results):
    upper.RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


def done(name):
    return (evaluate.RESULTS / f"{name}.json").is_file()


def run_lofo(name, scorer, shared_tokens=False):
    """Leave-one-fault-type-out. With ``shared_tokens``, a fold's tokens are fitted once and only the component search repeats."""
    current = [None]

    def fit(fold, held_out, spl, validation):
        data = combined.training(fold, spl)
        if shared_tokens and current[0] == fold["fold"]:
            return baselines.PCAMahalanobis.fit(scorer, *data, validation=validation)
        current[0] = fold["fold"]
        return scorer.fit(*data, validation=validation)

    if not (evaluate.LOFO_RESULTS / f"{name}-lofo.json").is_file():
        evaluate.lofo_evaluate(f"{name}-lofo", fit, log=log)


def run_spl():
    shared = {}
    for key in ("lower", "a", "a-release", "c", "b", "b-0.6", "d"):
        scorer = upper.maker(key, shared)()
        if not done(scorer.name):
            evaluate.evaluate(scorer, ks=(10,), log=log)
        if key != "a-release":
            run_lofo(scorer.name, scorer, shared_tokens=key == "c")
        log(f"SPL {key} done")
    results = load()
    results["components"] = {key: int(np.median([fold["components"] for fold in evaluate.load_results(NAMES[key])["folds"]])) for key in ("a", "a-release", "lower")}
    save(results)
    log(f"components {results['components']}")


def run_views():
    spl = evaluate.load_spl()
    for key in ELIGIBLE:
        spec, results = f"upper:{key}", load()
        for section, angles in (("view_shift", generalisation.ANGLES), ("view_shift_opposite", tuple(-a for a in generalisation.ANGLES))):
            if key not in results.get(section, {}):
                value = generalisation.view_shift(spec, angles, spl, log)
                results = load()
                results.setdefault(section, {})[key] = value
                save(results)
        log(f"views {key} done")


def noisy(protocol, level, seed=evaluate.SEED):
    """A protocol with keypoint noise on every shot."""
    if not level:
        return protocol
    rng = np.random.default_rng(seed)

    def add(values):
        values = np.array(values, float)
        values[..., :2] += rng.normal(0, level, values[..., :2].shape)
        return values

    return replace(protocol, queries=add(protocol.queries), references=add(protocol.references))


def run_noise():
    """Component counts chosen under noise, and SPL AUC under noise, per fold. No test player's score chooses anything."""
    spl = evaluate.load_spl()
    folds = json.loads(evaluate.datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
    chosen = []
    for fold in folds:
        views, metadata = combined.training(fold, spl)
        validation = noisy(evaluate.cached_protocol(fold["validation"][0], "fixed", spl), upper.KEYPOINT_NOISE)
        chosen.append(upper.upper_noise_part().fit(views, metadata, validation=validation).components)
    results = load()
    results["components"]["a-noise"] = int(np.median(chosen))
    results["components_under_noise_per_fold"] = chosen
    save(results)
    log(f"components under noise {chosen}")
    shared = {}
    for key in ("a-noise", "b-noise"):
        scorer = upper.maker(key, shared, results["components"])()
        if not done(scorer.name):
            evaluate.evaluate(scorer, ks=(10,), log=log)
    table = {}
    makers = {"B2": lambda: baselines.PCAMahalanobis(live.FINAL_COMPONENTS), "A, 240 components": upper.maker("a", {}, results["components"]),
              "A, components chosen under noise": upper.maker("a-noise", {}, results["components"])}
    for label, make in makers.items():
        rows = {level: [] for level in NOISE_LEVELS}
        for fold in folds:
            views, metadata = combined.training(fold, spl)
            scorer = make().fit(views, metadata)
            protocol = evaluate.cached_protocol(fold["test"][0], "random", spl)
            kinds = [kind for kind in protocol.info.fault.unique() if kind not in ("clean", KNEE)]
            for level in NOISE_LEVELS:
                case = noisy(evaluate.restrict(protocol, kinds), level)
                rows[level].append(case.mean_auc(scorer.score(case.queries, case.references[:evaluate.MAX_K])))
        table[label] = {str(level): float(np.mean(values)) for level, values in rows.items()}
        log(f"noise {label}: {table[label]}")
    results = load()
    results["noise_check"] = {"unit": "SPL random cameras, k = 10, mean AUC over the 4 non-knee faults; keypoint noise in torso lengths, added to the test player's shots", "table": table}
    save(results)


def merged_parts(parts):
    return {group: {key: np.concatenate([part[group][key] for part in parts]) for key in parts[0][group]} for group in parts[0]}


def of_fault(distances, fault):
    return {name: {key: value for key, value in group.items() if key in ("clean", "typical") or key[0] == fault} for name, group in distances.items()}


def own_summary(model, baseline, relative=True, n_bootstrap=OWN_BOOTSTRAP):
    """AUC overall and per fault, each with a bootstrap CI of the paired difference from ``baseline`` over later shots."""
    rng = np.random.default_rng(evaluate.SEED)
    picks_list = [{name: rng.integers(0, group["clean"].shape[1], group["clean"].shape[1]) for name, group in model.items()} for _ in range(n_bootstrap)]

    def compare(mine, other):
        differences = [generalisation.mean_auc(mine, picks) - generalisation.mean_auc(other, picks) for picks in picks_list]
        low, high = np.percentile(differences, [2.5, 97.5]).tolist()
        return {"auc": generalisation.mean_auc(mine), "baseline_auc": generalisation.mean_auc(other), "difference": generalisation.mean_auc(mine) - generalisation.mean_auc(other), "ci": [low, high]}

    report = generalisation.own_report(model)
    return {"overall": compare(model, baseline), **{fault: compare(of_fault(model, fault), of_fault(baseline, fault)) for fault in generalisation.OWN_FAULTS},
            "players": {name: {"r": row["r"] if relative else None, "auc": row["mean_auc"]} for name, row in report.items()}}


def run_own():
    spl = evaluate.load_spl()
    groups = generalisation.own_groups()
    components = upper.saved_components()
    live_b2 = generalisation.own_distances([live.final_b2()], groups)
    results = load()
    results["own"] = {"later_shots": {name: int(len(later)) for name, _, later in groups}, "b2_players": {name: {"r": row["r"], "auc": row["mean_auc"]} for name, row in generalisation.own_report(live_b2).items()},
                      "variants": {}, "against_fold_b2": {}}
    fold_b2 = merged_parts([generalisation.own_distances([scorer], groups) for _, scorer in generalisation.fold_scorers(generalisation.builder("B2")[1], spl)])
    shared = {}
    block = merged_parts([generalisation.own_distances([scorer], groups) for _, scorer in generalisation.fold_scorers(generalisation.builder(f"{upper.BLOCK}:pooled")[1], spl)])
    results["own"]["block_1"] = own_summary(block, live_b2)
    log(f"own block 1: {results['own']['block_1']['overall']['auc']:.4f} against live B2 {results['own']['block_1']['overall']['baseline_auc']:.4f}")
    for key in ("a", "a-release", "a-noise", "b", "b-0.6", "b-noise", "c", "d"):
        if key in upper.FITTED_ON_ALL:
            model = generalisation.own_distances([upper.final(key, spl, shared, components)], groups)
        else:
            model = merged_parts([generalisation.own_distances([scorer], groups) for _, scorer in generalisation.fold_scorers(generalisation.builder(f"upper:{key}")[1], spl)])
        results["own"]["variants"][key] = own_summary(model, live_b2, relative=key in ("a", "a-release", "a-noise", "c"))
        if key in ("c", "d"):
            results["own"]["against_fold_b2"][key] = own_summary(model, fold_b2, relative=False)["overall"]
        save(results)
        row = results["own"]["variants"][key]["overall"]
        log(f"own {key}: {row['auc']:.4f} against {row['baseline_auc']:.4f}, difference {row['difference']:+.4f}, CI {np.round(row['ci'], 4)}")


# ---------------------------------------------------------------- tables and the rule

def fault_table():
    """Per fault: SPL fixed, SPL random and leave-one-fault-type-out random, for the baselines and every variant."""
    rows = {}
    entries = {**BASELINES, **{LABELS[key]: name for key, name in NAMES.items()}}
    for label, name in entries.items():
        saved = evaluate.load_results(name)["settings"]
        rows[label] = {"mean_auc": {condition: saved[f"{condition}_k10"]["mean_auc"]["value"] for condition in ("fixed", "random")},
                       **{condition: {fault: value["value"] for fault, value in saved[f"{condition}_k10"]["fault_auc"].items()} for condition in ("fixed", "random")}}
        lofo_name = LOFO_NAMES.get(label, f"{name}-lofo")
        if (evaluate.LOFO_RESULTS / f"{lofo_name}.json").is_file():
            held = evaluate.load_lofo(lofo_name)["held_out"]
            rows[label]["held_out"] = {condition: {fault: held[fault][condition]["auc"]["value"] for fault in held} for condition in ("fixed", "random")}
    return rows


def non_knee(row):
    return float(np.mean([value for fault, value in row["random"].items() if fault != KNEE]))


def view_table(results):
    """AUC and r per angle and direction, for the baselines and the variants."""
    earlier = json.loads((ROOT / "data/pose/motionbert_generalisation.json").read_text(encoding="utf-8"))
    tenth = json.loads((ROOT / "data/pose/combined_models.json").read_text(encoding="utf-8"))
    table = {"B2": {"plus": earlier["view_shift"]["B2"], "minus": earlier["view_shift_opposite"]["B2"]},
             "block 1": {"plus": tenth["view_shift"]["mb-frozen-block1:pooled"], "minus": tenth["view_shift_opposite"]["mb-frozen-block1:pooled"]}}
    for key in ELIGIBLE:
        table[LABELS[key]] = {"plus": results["view_shift"][key], "minus": results["view_shift_opposite"][key]}
    return {label: {side: {str(angle): {"auc": row[str(angle if side == "plus" else -angle)]["auc"], "r": row[str(angle if side == "plus" else -angle)]["r"]} for angle in ANGLES} for side, row in sides.items()} for label, sides in table.items()}


def check(own, non_knee_auc, b2_non_knee):
    """The rule for one variant."""
    gain, low = own["difference"], own["ci"][0]
    checks = {"own_auc": own["auc"], "own_gain": gain, "own_ci": own["ci"], "own_passes": bool(gain >= MIN_GAIN and low > 0), "non_knee_random": non_knee_auc,
              "non_knee_loss": b2_non_knee - non_knee_auc, "spl_passes": bool(b2_non_knee - non_knee_auc <= MAX_LOSS)}
    return {**checks, "qualifies": checks["own_passes"] and checks["spl_passes"]}


def choose(checks):
    """Among qualifying variants, the highest own-footage AUC; None if none qualifies."""
    passing = {key: row for key, row in checks.items() if row["qualifies"]}
    return max(passing, key=lambda key: passing[key]["own_auc"]) if passing else None


def decide():
    results = load()
    faults_table = fault_table()
    results["per_fault"] = faults_table
    results["view_table"] = view_table(results)
    b2_non_knee = non_knee(faults_table["B2"])
    results["non_knee_random"] = {label: non_knee(row) for label, row in faults_table.items()}
    checks = {key: check(results["own"]["variants"][key]["overall"], non_knee(faults_table[LABELS[key]]), b2_non_knee) for key in ELIGIBLE}
    results["decision"] = {"rule": "own-footage AUC at least 0.05 above live B2 with the CI of the difference above 0, and SPL random AUC over the 4 non-knee faults at most 0.02 below B2. "
                                   "If several qualify, the highest own-footage AUC. Eligible: A, B at 0.8/0.2, C, D.", "b2_non_knee_random": b2_non_knee, "checks": checks, "chosen": choose(checks)}
    save(results)
    log(json.dumps({key: {name: (round(value, 4) if isinstance(value, float) else value) for name, value in row.items()} for key, row in checks.items()}, indent=0)[:1500])
    log(f"chosen: {results['decision']['chosen']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["spl", "views", "noise", "own", "decide", "calibrate", "all"])
    args = parser.parse_args()
    if args.command in ("spl", "all"):
        run_spl()
    if args.command in ("views", "all"):
        run_views()
    if args.command in ("noise", "all"):
        run_noise()
    if args.command in ("own", "all"):
        run_own()
    if args.command in ("decide", "all"):
        decide()
    if args.command == "calibrate":
        live.fit_score_calibration(make=upper.maker("a", {}, upper.saved_components()), path=live.UPPER_CALIBRATION_JSON, log=log)


if __name__ == "__main__":
    main()
