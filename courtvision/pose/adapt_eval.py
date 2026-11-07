"""Task 10h, before the freeze: V3-early, V3-late, V3b and A-real on SPL and the view-shift test only, as a check that they haven't forgotten
mocap. They trained on all our own footage, so they aren't evaluated on it, and nothing here reads the online videos.

The PCAs are fitted on the same mix of real windows and an equal number of SPL views, so A-real is a fair control for V3.

- spl: the standard protocol at k = 10, for every scoring.
- choose: each trained model keeps the scoring with the best mean AUC on the SPL validation players.
- views: the view-shift test, both directions, for the chosen scorings and A-real.
- candidates: the rule, and the best candidate, by SPL random-camera AUC over the non-knee faults.
- calibrate: a 0-100 mapping per candidate, V1's and V2's included, and A-real, with A's procedure.
- noise: A-real at keypoint noise 0.01, reported only, with A through the same code as a check.
- final-check: V3-early's final model through the whole scoring path on old own footage. Only counts are saved: it trained on that footage.
- aug-spl, aug-views, aug-decide, aug-calibrate, aug-final: task 10i. V3-aug next to V3-early and frozen block 1, on the same 2 SPL players. A 2-fold
  copy of the splits runs the evaluation code unchanged, and names ending -2p keep the saved 5-player results as they are.

Results go in data/pose/deep_adapted.json after every step, and a re-run skips finished steps.

Usage: python -m courtvision.pose.adapt_eval spl [--run v3-early] | choose | views | candidates | calibrate | noise | final-check | aug-spl | aug-views |
       aug-decide | aug-calibrate | aug-final | all
"""
import argparse
import contextlib
import json
import os

import numpy as np
import torch

from courtvision.pose import adapt_data, adapt_train, baselines, datasets, deep_eval, deep_last, dense, evaluate, generalisation, live, motionbert, score_diagnosis, upper, upper_eval
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/deep_adapted.json"
CALIBRATIONS = ROOT / "data/pose"
SCORINGS = {"v3-early": [f"v3-early-b{block}-{tokens}" for block in (1, 2) for tokens in ("all", "upper")], "v3-late": ["v3-late-all", "v3-late-upper"], "v3b": ["v3b"], "a-real": ["a-real"]}
MAX_LOSS = 0.03
TRAINED = ("v3-early", "v3-late", "v3b")
TWO_FOLDS = (0, 1)
TWO_FOLD_SPLITS = ROOT / "outputs/pose/splits_two_folds.json"
AUGMENTED = {"v3-aug-2p": "v3-aug", "v3-early-2p": "v3-early"}      # scored as V3-early's chosen scoring, block 1 upper tokens
BLOCK_2P = "block1-2p"
AUG_KEYS = ("v3-aug-2p", "v3-early-2p", BLOCK_2P)
FUSION_NOTE = "The distance is softplus(fused z), log(1 + exp(z)). A z-score can be negative, so its ratio to the references means nothing; softplus is positive and keeps a player's shots in order."


def log(message):
    print(message, flush=True)


def load():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save(results):
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, RESULTS_JSON)


def mixed(train_sequences, seed=evaluate.SEED):
    """All real windows and an equal number of the fold's SPL views."""
    real = adapt_data.load()[0].astype(float)
    rng = np.random.default_rng([seed, 3000])
    chosen = rng.choice(len(train_sequences), len(real), replace=len(real) > len(train_sequences))
    return np.concatenate([real, np.asarray(train_sequences, float)[chosen]])


def fold_of(metadata, validation):
    return adapt_train.FINAL if metadata.participant.nunique() == 5 else motionbert.fold_of(metadata, validation)


class V3Tokens(motionbert.MotionBERTTokens):
    """Features of a model fine-tuned on real footage. A model that isn't trained is an error: training is a separate step."""

    def __init__(self, run, block=None):
        super().__init__("mb-frozen", adapt_train.SEED)
        self.run_name, self.variant = run, motionbert.Variant(block=block)

    def fit(self, train_sequences, metadata, validation=None):
        folder = adapt_train.run_folder(self.run_name, fold_of(metadata, validation))
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        model = adapt_train.AdaptBackbone()
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(self.device).eval()
        self.fold_info = {"best_epoch": int(checkpoint["best_epoch"])}
        return self


class V3Pooled(motionbert.PooledScorer):
    """A trained model's tokens, PCA + Mahalanobis, with both PCAs on the real + SPL mix."""

    def __init__(self, run, block=None, upper_only=False, components=None, name=None):
        super().__init__("mb-frozen", adapt_train.SEED, components)
        self.upper_only, self.name = upper_only, name
        self.tokens = motionbert.H36MDense(V3Tokens(run, block))

    def fit(self, train_sequences, metadata, validation=None):
        sequences = mixed(train_sequences)
        self.tokens.fit(sequences, metadata, validation)
        baselines.PCAMahalanobis.fit(self, sequences, metadata, validation)
        self.fold_info.update(self.tokens.fold_info)
        return self

    def features(self, sequences):
        reduced = self.tokens.project(sequences)
        reduced = reduced[:, :, upper.UPPER_TOKENS] if self.upper_only else reduced
        return np.nan_to_num(reduced.reshape(len(reduced), -1))


class V3Dense(dense.DenseScorer):
    """V3b, scored as in task 9, with the per-joint PCAs on the real + SPL mix."""

    def fit(self, train_sequences, metadata, validation=None):
        self.features.fit(train_sequences, metadata, validation)
        self.fold_info = dict(getattr(self.features, "fold_info", {}))
        self.pca, self.cache = None, {}
        self.fit_pca(mixed(train_sequences))
        return self


class ARealPart(upper.BodyPart):
    """A, with its PCA and normal-variation model refitted on the real + SPL mix. Nothing else changes."""

    def fit(self, train_sequences, metadata, validation=None):
        return super().fit(mixed(train_sequences), metadata, validation)


def scorer(key, components=None):
    """An unfitted scorer; ``components`` is the fixed count, or None for the validation search."""
    if key == "a-real":
        part = ARealPart("a-real", upper.UPPER_JOINTS, "frame", upper.saved_components()["a"])
        return part
    if key in AUGMENTED:
        return V3Pooled(AUGMENTED[key], 1, True, components, key)
    if key == BLOCK_2P:
        block = generalisation.builder("mb-frozen-block1:pooled")[1]()
        block.name = key
        return block
    if key == "v3b":
        return V3Dense(dense.EncoderTokens(adapt_train.V2_START, adapt_train.SEED, True, None, "v3b"), "mahalanobis", name="v3b")
    upper_only = key.endswith("upper")
    if key.startswith("v3-early"):
        return V3Pooled("v3-early", int(key.split("-")[2][1:]), upper_only, components, key)
    return V3Pooled("v3-late", None, upper_only, components, key)


def maker(key):
    components = load().get("components", {}).get(key)
    return lambda: scorer(key, components)


def trained(run):
    return all((adapt_train.run_folder(run, fold) / "model.pt").is_file() for fold in range(5)) if run in TRAINED else True


def run_spl(runs=None):
    results = load()
    for run, keys in SCORINGS.items():
        if (runs and run not in runs) or not trained(run):
            continue
        for key in keys:
            if not upper_eval.done(key):
                evaluate.evaluate(scorer(key), ks=(10,), log=log)
            folds = evaluate.load_results(key)["folds"]
            if "components" in folds[0]:
                results.setdefault("components", {})[key] = int(np.median([fold["components"] for fold in folds]))
            choices = [fold.get("validation_mean_auc") for fold in folds]
            if all(choices):
                results.setdefault("validation_auc", {})[key] = float(np.mean([max(choice.values()) for choice in choices]))
            save(results)
            log(f"SPL {key} done")


def choose():
    """One scoring per trained model, by the SPL validation players only."""
    results = load()
    validation = results.get("validation_auc", {})
    chosen = {}
    for run in TRAINED:
        keys = [key for key in SCORINGS[run] if upper_eval.done(key)]
        if keys:
            chosen[run] = max(keys, key=lambda key: validation.get(key, 0.0))
    results["chosen"] = chosen
    save(results)
    log(f"chosen scorings: {chosen}")


def run_views():
    spl = evaluate.load_spl()
    keys = [*load().get("chosen", {}).values(), "a-real"]
    for key in keys:
        for section, angles in (("view_shift", generalisation.ANGLES), ("view_shift_opposite", tuple(-angle for angle in generalisation.ANGLES))):
            if key not in load().get(section, {}):
                value = generalisation.view_shift(f"adapt:{key}", angles, spl, log)
                results = load()
                results.setdefault(section, {})[key] = value
                save(results)
        log(f"views {key} done")


def spl_row(key):
    saved = evaluate.load_results(key)["settings"]
    return {condition: {fault: value["value"] for fault, value in saved[f"{condition}_k10"]["fault_auc"].items()} for condition in ("fixed", "random")}


def candidates():
    results = load()
    block = upper_eval.load()["non_knee_random"]["block 1"]
    done = [key for keys in SCORINGS.values() for key in keys if upper_eval.done(key)]
    results["per_fault"] = {key: spl_row(key) for key in done}
    results["non_knee_random"] = {key: upper_eval.non_knee(row) for key, row in results["per_fault"].items()}
    chosen = results.get("chosen", {})
    joined = {run: key for run, key in chosen.items() if results["non_knee_random"][key] >= block - MAX_LOSS}
    best = max(joined.values(), key=lambda key: results["non_knee_random"][key]) if joined else None
    results["decision"] = {"rule": "docs/pose_plan.md, Task 10h: pre-registration", "block_1_non_knee": block, "bar": block - MAX_LOSS, "candidates": joined, "best_candidate": best}
    save(results)
    log(json.dumps(results["decision"], indent=0))


def to_calibrate(results, deep_candidates):
    """{key: maker} of the candidates and A-real."""
    makers = {key: maker(key) for key in [*results.get("decision", {}).get("candidates", {}).values(), "a-real"]}
    return {**makers, **{key: deep_last.mapping_maker(key) for key in deep_candidates}}


def calibrate():
    """A 0-100 mapping for each candidate and A-real, with A's procedure. A failure is recorded, and the next one runs."""
    results = load()
    deep_candidates = deep_last.saved().get("decision", {}).get("candidates", [])
    results.pop("calibration_skipped", None)
    save(results)
    for key, make in to_calibrate(results, deep_candidates).items():
        path = CALIBRATIONS / f"score_calibration_{key}.json"
        if path.is_file():
            continue
        try:
            live.fit_score_calibration(make=make, path=path, log=log)
            if key == "fusion":
                path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "fusion_distance": FUSION_NOTE}, indent=1) + "\n", encoding="utf-8", newline="\n")
        except Exception as error:                    # one scorer's failure mustn't stop the others while the owner is away
            results.setdefault("calibration_failed", {})[key] = repr(error)
            save(results)
            log(f"calibration {key} failed: {error!r}")


def run_noise():
    """Report-only. A goes through the same code first, so a difference from section 6.4 would show."""
    spl = evaluate.load_spl()
    results = load()
    results["noise"] = {"a-check": deep_eval.noise_row(lambda: upper.upper_part(upper.saved_components()["a"]), spl), "a-real": deep_eval.noise_row(maker("a-real"), spl)}
    save(results)
    log(f"noise: {results['noise']}")


def final_check(key="v3-early-b1-upper", run="v3-early", mapping=None, section=None):
    """Fit on all 5 SPL players with the final model, enrol on each old recording, and score the rest to 0-100, through ``live.FormScorer``.
    Saves counts only. The model trained on this footage, so a score from it means nothing, and none is kept or printed."""
    spl = evaluate.load_spl()
    scorer = maker(key)().fit(*evaluate.training_data(sorted(spl[1].participant.unique()), spl))
    saved = torch.load(adapt_train.run_folder(run, adapt_train.FINAL) / "model.pt", map_location="cpu", weights_only=False)
    if scorer.fold_info["best_epoch"] != saved["best_epoch"]:
        raise ValueError(f"not the final model: epoch {scorer.fold_info['best_epoch']}, saved {saved['best_epoch']}")
    calibration = json.loads((CALIBRATIONS / f"score_calibration_{mapping or key}.json").read_text(encoding="utf-8"))
    sequences, table = score_diagnosis.own_shots(mined=True)
    scored, recordings = 0, 0
    for _, group in table.groupby(["player", "recording"]):
        windows = sequences[group.row.to_numpy()]
        if len(windows) <= live.ENROLMENT_SHOTS:
            continue
        profile = live.FormScorer(windows[:live.ENROLMENT_SHOTS], scorer, calibration=calibration)
        for window in windows[live.ENROLMENT_SHOTS:]:
            card = profile.score(window)
            if card["score_method"] != "calibrated" or not 0 <= card["score"] <= 100 or not np.isfinite(card["distance"]):
                raise ValueError(f"bad card: method {card['score_method']}, finite {np.isfinite(card['distance'])}")
            scored += 1
        recordings += 1
    if not scored:
        raise ValueError("nothing was scored")
    results = load()
    check = {"scorer": key, "best_epoch": saved["best_epoch"], "recordings": recordings, "shots_scored": scored, "passed": True}
    (results.setdefault(section, {}) if section else results)["final_check"] = check
    save(results)
    log(f"final check: {check}")


@contextlib.contextmanager
def two_folds():
    """The evaluation code as it is, on the 2 folds that have V3-aug models."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    TWO_FOLD_SPLITS.write_text(json.dumps({**splits, "folds": [fold for fold in splits["folds"] if fold["fold"] in TWO_FOLDS]}), encoding="utf-8")
    original, datasets.SPLITS = datasets.SPLITS, TWO_FOLD_SPLITS
    try:
        yield
    finally:
        datasets.SPLITS = original


def run_aug_spl():
    """SPL at k = 10 on the same 2 players, for V3-aug and its two references."""
    with two_folds():
        for key in AUG_KEYS:
            if not upper_eval.done(key):
                evaluate.evaluate(scorer(key), ks=(10,), log=log)
            results = load()
            folds = evaluate.load_results(key)["folds"]
            if "components" in folds[0]:
                results.setdefault("components", {})[key] = int(np.median([fold["components"] for fold in folds]))
            row = results.setdefault("v3_aug", {}).setdefault("spl", {})
            row[key] = {"per_fault": spl_row(key), "non_knee_random": upper_eval.non_knee(spl_row(key)), "per_player": {fold["test"]: fold["mean_auc"] for fold in evaluate.load_results(key)["settings"]["random_k10"]["per_fold"]}}
            save(results)
            log(f"SPL {key}: non-knee {row[key]['non_knee_random']:.3f}")


def run_aug_views():
    spl = evaluate.load_spl()
    with two_folds():
        for key in AUG_KEYS:
            for section, angles in (("view_shift", generalisation.ANGLES), ("view_shift_opposite", tuple(-angle for angle in generalisation.ANGLES))):
                if key not in load().get("v3_aug", {}).get(section, {}):
                    value = generalisation.view_shift(f"adapt:{key}", angles, spl, log)
                    results = load()
                    results.setdefault("v3_aug", {}).setdefault(section, {})[key] = value
                    save(results)
            log(f"views {key} done")


def joins(non_knee, block_non_knee):
    """The rule of task 10i: no more than 0.03 below block 1, on the same players."""
    return bool(non_knee >= block_non_knee - MAX_LOSS)


def aug_decide():
    results = load()
    spl = results["v3_aug"]["spl"]
    mine, early, block = (spl[key]["non_knee_random"] for key in AUG_KEYS)
    results["v3_aug"]["decision"] = {"rule": "docs/pose_plan.md, Task 10i: pre-registration", "players": 2, "v3_aug": mine, "v3_early": early, "block_1": block, "bar": block - MAX_LOSS, "becomes_candidate": joins(mine, block),
                                     "five_player_bar_reported_only": upper_eval.load()["non_knee_random"]["block 1"] - MAX_LOSS}
    save(results)
    log(json.dumps(results["v3_aug"]["decision"]))


def aug_calibrate():
    """Only if V3-aug joins. The mapping rests on 2 players, as only 2 fold models exist."""
    if not load()["v3_aug"]["decision"]["becomes_candidate"]:
        log("V3-aug doesn't join, so it has no mapping")
        return
    path = CALIBRATIONS / "score_calibration_v3-aug.json"
    if not path.is_file():
        with two_folds():
            live.fit_score_calibration(make=maker("v3-aug-2p"), path=path, log=log)


def aug_final():
    if load()["v3_aug"]["decision"]["becomes_candidate"]:
        final_check("v3-aug-2p", "v3-aug", "v3-aug", "v3_aug")


STEPS = {"spl": run_spl, "choose": choose, "views": run_views, "candidates": candidates, "calibrate": calibrate, "noise": run_noise, "final-check": final_check}
AUG_STEPS = {"aug-spl": run_aug_spl, "aug-views": run_aug_views, "aug-decide": aug_decide, "aug-calibrate": aug_calibrate, "aug-final": aug_final}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*STEPS, *AUG_STEPS, "all"])
    parser.add_argument("--run", nargs="+", help="spl only: these models")
    args = parser.parse_args()
    if args.command == "spl":
        run_spl(args.run)
        return
    if args.command in AUG_STEPS:
        AUG_STEPS[args.command]()
        return
    for name, step in STEPS.items():
        if args.command in (name, "all"):
            step()
            log(f"step {name} done")


if __name__ == "__main__":
    main()
