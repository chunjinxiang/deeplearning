"""Task 10h, before the freeze: V1, V2 and their fusion with A, as in task 10g, against A and B2, and the rule fixed in docs/pose_plan.md.

- spl: the standard protocol at k = 10, then each variant's fixed component count.
- own: the task 11c protocol on own adaptation shots. A variant is fitted on all 5 SPL players, as A is. This also names the better variant
  for the fusion. No reserved clip and no 6 Nov footage: ``generalisation.own_groups`` reads adaptation shots.
- fusion: the better variant + A at equal weights, on SPL and own footage.
- views: the view-shift test in both directions.
- noise: SPL random-camera AUC over the non-knee faults at keypoint noise 0.01, as the bar is A at that noise.
- reproduce: the V1 code with masking off gives block 1's own-footage AUC, and the own path gives A's.
- decide: the rule.

Results go in data/pose/deep_last.json after every step, and a re-run skips finished steps.

Usage: python -m courtvision.pose.deep_eval spl | own | fusion | views | noise | reproduce | decide | all
"""
import argparse
import json
import os

import numpy as np

from courtvision.pose import baselines, deep_last, evaluate, generalisation, live, motionbert, upper, upper_eval
from courtvision.pose.shot_index import ROOT

MIN_GAIN, CANDIDATE_GAP, MAX_LOSS = 0.03, 0.03, 0.02
NOISE = (0.0, 0.01)
NAMES = {"v1": "v1-legs-masked-fixed-all", "v1-upper": "v1-legs-masked-fixed-upper", "v1-crop": "v1-legs-masked-crop-all", "v1-upper-crop": "v1-legs-masked-crop-upper",
         "v2": "v2-body-frame-3d", "fusion": "deep-fusion-0.5"}


def log(message):
    print(message, flush=True)


def load():
    return deep_last.saved()


def save(results):
    """Write to a temporary file, then replace, so a stop can't leave half a file."""
    temporary = deep_last.RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, deep_last.RESULTS_JSON)


def update(section, key, value):
    results = load()
    results.setdefault(section, {})[key] = value
    save(results)


def run_spl():
    for key in deep_last.KEYS:
        scorer = deep_last.scorer(key)
        if not upper_eval.done(scorer.name):
            evaluate.evaluate(scorer, ks=(10,), log=log)
        log(f"SPL {key} done")
    results = load()
    results["components"] = {key: int(np.median([fold["components"] for fold in evaluate.load_results(NAMES[key])["folds"]])) for key in deep_last.KEYS}
    save(results)
    log(f"components {results['components']}")


def final(make, spl):
    """Fitted on all 5 SPL players, as A is."""
    return make().fit(*evaluate.training_data(sorted(spl[1].participant.unique()), spl))


def own_baselines(spl, groups):
    a = generalisation.own_distances([upper.final("a", spl, {}, upper.saved_components())], groups)
    return a, generalisation.own_distances([live.final_b2()], groups)


def own_row(model, a, b2):
    row = upper_eval.own_summary(model, a)
    row["against_b2"] = upper_eval.own_summary(model, b2)["overall"]
    return row


def run_own():
    spl, groups = evaluate.load_spl(), generalisation.own_groups()
    a, b2 = own_baselines(spl, groups)
    results = load()
    results["own_baselines"] = {"a": generalisation.mean_auc(a), "b2": generalisation.mean_auc(b2), "later_shots": {name: int(len(later)) for name, _, later in groups}}
    save(results)
    for key in deep_last.KEYS:
        if key not in load().get("own", {}):
            model = generalisation.own_distances([final(deep_last.maker(key), spl)], groups)
            update("own", key, own_row(model, a, b2))
        row = load()["own"][key]["overall"]
        log(f"own {key}: {row['auc']:.4f} against A {row['baseline_auc']:.4f}, difference {row['difference']:+.4f}, CI {np.round(row['ci'], 4)}")
    results = load()
    results["best"] = max(deep_last.ELIGIBLE, key=lambda key: results["own"][key]["overall"]["auc"])
    save(results)
    log(f"better variant for the fusion: {results['best']}")


def run_fusion():
    make = deep_last.maker("fusion")
    scorer = make()
    if not upper_eval.done(scorer.name):
        evaluate.evaluate(scorer, ks=(10,), log=log)
    if "fusion" not in load().get("own", {}):
        spl, groups = evaluate.load_spl(), generalisation.own_groups()
        a, b2 = own_baselines(spl, groups)
        update("own", "fusion", own_row(generalisation.own_distances([final(deep_last.maker("fusion"), spl)], groups), a, b2))
    row = load()["own"]["fusion"]["overall"]
    log(f"own fusion: {row['auc']:.4f} against A {row['baseline_auc']:.4f}, difference {row['difference']:+.4f}, CI {np.round(row['ci'], 4)}")


def run_views():
    spl = evaluate.load_spl()
    for key in (*deep_last.ELIGIBLE, "fusion"):
        for section, angles in (("view_shift", generalisation.ANGLES), ("view_shift_opposite", tuple(-angle for angle in generalisation.ANGLES))):
            if key not in load().get(section, {}):
                update(section, key, generalisation.view_shift(f"deep:{key}", angles, spl, log))
        log(f"views {key} done")


def noise_row(make, spl):
    """{noise level: AUC over the non-knee faults}, random cameras, mean over the folds. No test player's score chooses anything."""
    rows = {level: [] for level in NOISE}
    for fold in json.loads(evaluate.datasets.SPLITS.read_text(encoding="utf-8"))["folds"]:
        views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        scorer = make().fit(views, metadata)
        protocol = evaluate.cached_protocol(fold["test"][0], "random", spl)
        kinds = [kind for kind in protocol.info.fault.unique() if kind not in ("clean", upper_eval.KNEE)]
        for level in NOISE:
            case = upper_eval.noisy(evaluate.restrict(protocol, kinds), level)
            rows[level].append(case.mean_auc(scorer.score(case.queries, case.references[:evaluate.MAX_K])))
    return {str(level): float(np.mean(values)) for level, values in rows.items()}


def run_noise():
    spl = evaluate.load_spl()
    for key in (*deep_last.ELIGIBLE, "fusion"):
        if key in load().get("noise", {}):
            continue
        update("noise", key, noise_row(deep_last.maker(key), spl))
        log(f"noise {key}: {load()['noise'][key]}")


def run_reproduce():
    """With masking off, V1's scorer is block 1. A through the own path. Both must match the saved figures."""

    class Unmasked(deep_last.LegsMasked):
        def __init__(self):
            super().__init__("crop")
            self.tokens = motionbert.H36MDense(motionbert.MotionBERTTokens("mb-frozen-block1", 0))

    spl, groups = evaluate.load_spl(), generalisation.own_groups()
    block = upper_eval.merged_parts([generalisation.own_distances([scorer], groups) for _, scorer in generalisation.fold_scorers(Unmasked, spl)])
    a = own_baselines(spl, groups)[0]
    saved = upper_eval.load()["own"]
    update("reproduce", "checks", {"block_1": {"here": generalisation.mean_auc(block), "saved": saved["block_1"]["overall"]["auc"]},
                                   "a": {"here": generalisation.mean_auc(a), "saved": saved["variants"]["a"]["overall"]["auc"]}})
    log(json.dumps(load()["reproduce"]))


def spl_row(key):
    saved = evaluate.load_results(NAMES[key])["settings"]
    return {condition: {fault: value["value"] for fault, value in saved[f"{condition}_k10"]["fault_auc"].items()} for condition in ("fixed", "random")}


def check(own, non_knee, a_noisy):
    """The rule for one variant."""
    gain, low = own["difference"], own["ci"][0]
    default = bool(gain >= MIN_GAIN and low > 0 and a_noisy - non_knee <= MAX_LOSS)
    return {"own_auc": own["auc"], "own_gain": gain, "own_ci": own["ci"], "non_knee_random": non_knee, "spl_bar": a_noisy - MAX_LOSS, "default": default,
            "candidate": bool(gain >= -CANDIDATE_GAP)}


def decide():
    results = load()
    a_noisy = upper_eval.load()["noise_check"]["table"]["A, 240 components"]["0.01"]
    keys = (*deep_last.ELIGIBLE, "fusion")
    results["per_fault"] = {key: spl_row(key) for key in (*deep_last.KEYS, "fusion")}
    results["non_knee_random"] = {key: upper_eval.non_knee(row) for key, row in results["per_fault"].items()}
    checks = {key: check(results["own"][key]["overall"], results["non_knee_random"][key], a_noisy) for key in keys}
    results["decision"] = {"rule": "docs/pose_plan.md, Task 10h: pre-registration", "a_noise_0.01": a_noisy, "checks": checks,
                           "default": [key for key, row in checks.items() if row["default"]], "candidates": [key for key, row in checks.items() if row["candidate"]]}
    save(results)
    log(json.dumps({key: {name: (round(value, 4) if isinstance(value, float) else value) for name, value in row.items()} for key, row in checks.items()}, indent=0))
    log(f"default: {results['decision']['default']}, candidates: {results['decision']['candidates']}")


STEPS = {"spl": run_spl, "own": run_own, "fusion": run_fusion, "views": run_views, "noise": run_noise, "reproduce": run_reproduce, "decide": decide}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*STEPS, "all"])
    args = parser.parse_args()
    for name, step in STEPS.items():
        if args.command in (name, "all"):
            step()
            log(f"step {name} done")


if __name__ == "__main__":
    main()
