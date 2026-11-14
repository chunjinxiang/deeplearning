"""The frozen scorers and candidates of the final tests, fitted on all 5 SPL players and saved, with their hashes.

Every scorer here is fitted on SPL only, with the component count fixed before the tests. ``freeze`` fits them once, saves each fit, and records
in data/pose/frozen_models.json the settings, the hash of every checkpoint, mapping and saved fit, and a fingerprint: the distances of a fixed SPL
batch. ``load`` gives back the saved fits and refuses any whose hash or fingerprint differs, so the tests can only use what was frozen.

Usage: python -m courtvision.pose.frozen freeze | check
"""
import argparse
import hashlib
import json
import pickle

import numpy as np

from courtvision.pose import adapt_eval, adapt_train, baselines, deep_last, evaluate, extract, live, motionbert, threads, upper
from courtvision.pose.shot_index import ROOT, digest

FROZEN_JSON = ROOT / "data/pose/frozen_models.json"
FOLDER = ROOT / "outputs/pose/models/frozen"
BLOCK_1_COMPONENTS = 240        # the median of block 1's 5 validation-chosen counts (160, 240, 200, 240, 240), as A got 240
POSE_MODEL = "yolo11m-pose"     # stock Accurate at 1280 px for every test
MAPPINGS = {"B2": "score_calibration.json", "A": "score_calibration_upper.json", "V1 upper": "score_calibration_v1-upper.json",
            "V1 upper + A": "score_calibration_fusion.json", "V3-early": "score_calibration_v3-early-b1-upper.json",
            "V3-aug": "score_calibration_v3-aug.json", "A-real": "score_calibration_a-real.json"}
SETTINGS = {
    "B2": "PCA + Mahalanobis on all 17 joints, 160 components",
    "A": "B2 on nose, shoulders, elbows and wrists, centred on the shoulders in every frame, 240 components",
    "block 1": f"frozen MotionBERT block 1, pooled, {BLOCK_1_COMPONENTS} components",
    "B2 + block 1": f"z-scores of B2 (160) and block 1 ({BLOCK_1_COMPONENTS}) against the enrolment, equal weights",
    "V1 upper": "frozen MotionBERT block 1 with the legs masked, fixed scale, upper tokens, 240 components",
    "V1 upper + A": "z-scores of V1 upper and A against the enrolment, equal weights; mapping on softplus(z)",
    "V3-early": "MotionBERT with blocks 1-2 fine-tuned on real footage, final model, block 1 upper tokens, 160 components, PCA on real + SPL",
    "V3-aug": "V3-early with geometric augmentation, final model, block 1 upper tokens, 200 components, PCA on real + SPL",
    "A-real": "A with its PCA and normal-variation model on real + SPL, 240 components"}
ROLES = {"B2": "reference", "A": "default", "block 1": "Deep candidate (session)", "B2 + block 1": "report only", "V1 upper": "candidate (online and session)",
         "V1 upper + A": "candidate (online and session)", "V3-early": "candidate (online)", "V3-aug": "candidate (online)", "A-real": "classical control (online)"}
SESSION = ("B2", "A", "block 1", "B2 + block 1", "V1 upper", "V1 upper + A")         # V3 and A-real trained on the session
ONLINE = tuple(SETTINGS)


def block_1():
    scorer = motionbert.scorers_for("mb-frozen-block1", 0)["pooled"]
    scorer.fixed_components = BLOCK_1_COMPONENTS
    return scorer


def makers():
    """{name: a function returning the unfitted scorer}."""
    return {"B2": lambda: baselines.PCAMahalanobis(live.FINAL_COMPONENTS), "A": upper.maker("a", {}, upper.saved_components()), "block 1": block_1,
            "B2 + block 1": lambda: upper.FixedWeight(upper.Parts("b2-block1", baselines.PCAMahalanobis(live.FINAL_COMPONENTS), block_1()), 0.5),
            "V1 upper": deep_last.maker("v1-upper"), "V1 upper + A": deep_last.maker("fusion"), "V3-early": adapt_eval.maker("v3-early-b1-upper"),
            "V3-aug": adapt_eval.maker("v3-aug-2p"), "A-real": adapt_eval.maker("a-real")}


def slug(name):
    return name.lower().replace(" + ", "-plus-").replace(" ", "-")


def fingerprint(scorer, spl=None):
    """sha256 of the distances, rounded to 4 decimals, of 30 fixed SPL shots against 10 references. Taken on a fit loaded from its file, so no
    cached token from the fit enters: cached and recomputed tokens differ by about 1e-5, from batching."""
    protocol = evaluate.cached_protocol("P0001", "fixed", spl or evaluate.load_spl(), evaluate.SEED)
    values = np.round(np.asarray(scorer.score(protocol.queries[:30], protocol.references[:10]), float), 4)
    return hashlib.sha256(values.tobytes()).hexdigest()


def clear(scorer):
    """Drop what scoring doesn't need once the scorer has scored (fusions fit on first use): training features, data waiting for a fit,
    cached PCAs and remembered distances."""
    pair = getattr(scorer, "pair", None)
    parts = [scorer, pair, getattr(pair, "b2", None), getattr(pair, "other", None)]
    parts += [getattr(part, "tokens", None) for part in list(parts)]
    for part in parts:
        if part is None:
            continue
        if isinstance(getattr(part, "train", None), np.ndarray):
            part.train = None
        for attribute in ("fitted", "memo", "cache"):
            if isinstance(getattr(part, attribute, None), dict):
                setattr(part, attribute, {})
        if getattr(part, "pending", None) is not None and getattr(part, "fitted_key", None) == getattr(part, "key", object()):
            part.pending = None
    return scorer


def freeze(log=print):
    spl = evaluate.load_spl()
    views, metadata = evaluate.training_data(sorted(spl[1].participant.unique()), spl)
    FOLDER.mkdir(parents=True, exist_ok=True)
    record = {"frozen": None, "pose_model": {"name": POSE_MODEL, "imgsz": extract.IMGSZ, "sha256": extract.MODELS[POSE_MODEL]},
              "checkpoints": {"MotionBERT-Lite": digest(motionbert.weights()),
                              "V3-early final": digest(adapt_train.run_folder("v3-early", adapt_train.FINAL) / "model.pt"),
                              "V3-aug final": digest(adapt_train.run_folder("v3-aug", adapt_train.FINAL) / "model.pt")},
              "scorers": {}}
    for name, make in makers().items():
        fitted = live.final_b2() if name == "B2" else make().fit(views, metadata)
        fingerprint(fitted, spl)                                    # fusions fit on first use
        path = FOLDER / f"{slug(name)}.pkl"
        with open(path, "wb") as f:
            pickle.dump(clear(fitted), f)
        prints = []
        for _ in range(2):
            with open(path, "rb") as f:
                prints.append(fingerprint(pickle.load(f), spl))
        if prints[0] != prints[1]:
            raise ValueError(f"{name}: two loads of the saved fit score differently")
        expected = prints[0]
        mapping = MAPPINGS.get(name)
        record["scorers"][name] = {"role": ROLES[name], "settings": SETTINGS[name], "tests": [test for test, names in (("online", ONLINE), ("session", SESSION)) if name in names],
                                   "fit_sha256": digest(path), "fingerprint": expected,
                                   "mapping": None if mapping is None else {"file": f"data/pose/{mapping}", "sha256": digest(ROOT / "data/pose" / mapping)}}
        log(f"{name}: frozen, {path.stat().st_size / 1e6:.0f} MB")
        FROZEN_JSON.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


_FITS = {}


def saved_fit(name, device=None, backend="torch"):
    """One frozen fit for the app, checked by its hash only (the fingerprint needs SPL data), or None with a warning if it isn't on this
    machine. Fits aren't committed. Its MotionBERT goes to ``device``, or to ONNX Runtime with an ONNX or OpenVINO backend (``deploy.place``)."""
    from courtvision.pose import deploy
    device = deploy.resolve_device(device)
    key = (name, device, backend)
    if key not in _FITS:
        import warnings
        row, path = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))["scorers"][name], FOLDER / f"{slug(name)}.pkl"
        if not path.is_file():
            warnings.warn(f"{path.name} isn't in {FOLDER.relative_to(ROOT).as_posix()}, so the app falls back to upper-body A.", stacklevel=3)
            return None
        if digest(path) != row["fit_sha256"]:
            raise ValueError(f"{path.name} isn't the frozen fit")
        with open(path, "rb") as f, deploy.tensors_on(device):
            _FITS[key] = threads.pin(deploy.place(pickle.load(f), device, backend, onnx_allowed=name in deploy.ONNX_SCORERS))
    return _FITS[key]


def load(names=None):
    """{name: fitted scorer} from the saved fits, refusing any that isn't the frozen one. The checks run at the freeze's thread count, and each
    fit scores at it afterwards (``threads.pin``), whatever was imported before."""
    record = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    spl, out = evaluate.load_spl(), {}
    with threads.freeze_threads():
        for name in names or record["scorers"]:
            row, path = record["scorers"][name], FOLDER / f"{slug(name)}.pkl"
            if digest(path) != row["fit_sha256"]:
                raise ValueError(f"{name}: the saved fit isn't the frozen one")
            with open(path, "rb") as f:
                out[name] = pickle.load(f)
            if fingerprint(out[name], spl) != row["fingerprint"]:
                raise ValueError(f"{name}: scores differ from the frozen fingerprint")
            mapping = row["mapping"]
            if mapping and digest(ROOT / mapping["file"]) != mapping["sha256"]:
                raise ValueError(f"{name}: its mapping changed after the freeze")
            threads.pin(out[name])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["freeze", "check"])
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        print(sorted(load()))


if __name__ == "__main__":
    main()
