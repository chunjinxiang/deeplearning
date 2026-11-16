"""UI-PRMD transfer test: does personalised consistency scoring transfer to rehab movements? Pre-registered in docs/pose_plan.md
("UI-PRMD transfer test", 16 Nov) before any score. A separate experiment: no frozen scorer, mapping, setting or result changes.

Data: UI-PRMD (Vakanski, Jun, Paul, Baker, "A Data Set of Human Body Movements for Physical Rehabilitation Exercises", Data 3(1):2, 2018,
doi 10.3390/data3010002), Open Data Commons PDDL-1.0, from the authors' Zenodo record (doi 10.5281/zenodo.23104965) into data/raw/uiprmd/,
which git ignores. Kinect v2 segmented repetitions, correct and incorrect: 10 movements x 10 subjects x 10 repetitions each.

Conversion: Kinect positions are relative to the parent joint, in the parent's frame. They are made absolute exactly as the authors'
UI-PRMD Visualize/Animation.m does (each offset rotated by the chain of its ancestors' Z*Y*X Euler angles, in degrees), without the smoothing
that file applies for display. Then a pinhole projection from the Kinect's own viewpoint (front view), mapping to COCO-17 (eyes and ears at
confidence 0, every mapped joint at 1), linear resampling of each repetition to the 48-frame window, and our 2D normalisation.

Usage: python -m courtvision.pose.uiprmd download | windows | evaluate | session-check (post-hoc) | all
"""
import argparse
import hashlib
import json
import os
import urllib.parse
import urllib.request
import zipfile

import numpy as np

from courtvision.pose import preprocess
from courtvision.pose.shot_index import ROOT

RAW = ROOT / "data/raw/uiprmd"
EXTRACTED = RAW / "extracted"
CACHE = ROOT / "outputs/pose/uiprmd/windows.npz"
MANIFEST_JSON = ROOT / "data/pose/uiprmd_manifest.json"
RESULTS_JSON = ROOT / "data/pose/uiprmd_results.json"
RECORD = "https://zenodo.org/records/23104965/files/"
FILES = {"Segmented Movements.zip": "7626dfdd0ceb3a7cebf9e1e0d0cb173f", "Incorrect Segmented Movements.zip": "edce6554a6a295729a23f8209f50dea4",
         "README.md": "e0e598d5f0a9e1276705ca63e944c349", "UI-PRMD Visualize.zip": "384ce6d58afabfc39524f76ab9419eef"}
MOVEMENTS = {1: "deep squat", 2: "hurdle step", 3: "inline lunge", 4: "side lunge", 5: "sit to stand", 6: "standing active straight leg raise",
             7: "standing shoulder abduction", 8: "standing shoulder extension", 9: "standing shoulder internal-external rotation",
             10: "standing shoulder scaption"}
GROUPS = {"upper-limb": (7, 8, 9, 10), "lower-body": (1, 2, 3, 4, 5, 6),
          "lower-body without m03-m05 (descriptive)": (1, 2, 6)}     # the authors say their conversion is unnatural for m03-m05
SUBJECTS = tuple(range(1, 11))
ENROL, SEED, BOOTSTRAP = 5, 0, 2000
FROZEN = ("V1 upper", "V1 upper + A", "block 1", "A", "B2")
REFIT = {"A (refit)": "a", "B2 (refit)": "b2"}
PRIMARY = ("V1 upper", "upper-limb")
SECONDARY = (("block 1", "lower-body"), ("B2", "lower-body"))
BAR = 0.6

# Kinect joints (1-based in the authors' code): parents, and the angle row whose rotation each joint's chain starts from, as in Animation.m
PARENT = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 3, 8: 7, 9: 8, 10: 9, 11: 3, 12: 11, 13: 12, 14: 13, 15: 1, 16: 15, 17: 16, 18: 17, 19: 1, 20: 19,
          21: 20, 22: 21}
CHAIN_START = {2: 1, 7: 3, 11: 3, 15: 1, 19: 1}         # a chain's first rotation is the angle of this joint; later ones multiply the parent's
# COCO-17 index -> Kinect joint (1-based): Brekel segment names give each segment's start joint
COCO_FROM_KINECT = {0: 5, 5: 8, 6: 12, 7: 9, 8: 13, 9: 10, 10: 14, 11: 15, 12: 19, 13: 16, 14: 20, 15: 17, 16: 21}
NO_KINECT_JOINT = (1, 2, 3, 4)                         # COCO eyes and ears


def log(message):
    print(message, flush=True)


# ---------------------------------------------------------------- download

def download():
    """The four files from the authors' Zenodo record, each checked against its MD5, then extracted (paths inside the archives checked)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = RAW / name
        if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest() != md5:
            request = urllib.request.Request(RECORD + urllib.parse.quote(name) + "?download=1", headers={"User-Agent": "research-data-download"})
            with urllib.request.urlopen(request, timeout=600) as response, open(path, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f"{name}: MD5 doesn't match the Zenodo record")
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                if any(m.startswith("/") or ".." in m.split("/") for m in archive.namelist()):
                    raise ValueError(f"{name}: unsafe path in the archive")
                archive.extractall(EXTRACTED)
        log(f"{name}: MD5 matches")


# ---------------------------------------------------------------- conversion

def rotation(degrees):
    """Animation.m's eulers_2_rot_matrix: R = Rz(alpha_z) Ry(beta_y) Rx(gamma_x), from [gamma_x, beta_y, alpha_z] in degrees."""
    x, y, z = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def absolute(positions, angles):
    """[T, 22, 3] absolute joints from relative positions and joint angles [T, 22, 3], as Animation.m converts them."""
    out = np.array(positions, float)
    for t in range(len(out)):
        rotations = {}
        for joint in range(2, 23):                          # parents always come first in this order
            parent = PARENT[joint]
            if joint in CHAIN_START:
                rotations[joint] = rotation(angles[t, CHAIN_START[joint] - 1])
            else:
                rotations[joint] = rotations[parent] @ rotation(angles[t, parent - 1])
            out[t, joint - 1] = rotations[joint] @ positions[t, joint - 1] + out[t, parent - 1]
    return out


def project(joints):
    """Pinhole projection from the Kinect's viewpoint (+X right, +Y up, +Z towards the viewer; the subject at negative Z): image coordinates
    with y down, unit focal length."""
    depth = -joints[..., 2]
    return np.stack([joints[..., 0] / depth, -joints[..., 1] / depth], axis=-1)


def to_coco(image):
    """[T, 22, 2] image points -> [T, 17, 3] COCO keypoints; eyes and ears at confidence 0."""
    out = np.zeros((len(image), 17, 3))
    for coco, kinect in COCO_FROM_KINECT.items():
        out[:, coco, :2] = image[:, kinect - 1]
        out[:, coco, 2] = 1.0
    out[:, NO_KINECT_JOINT, :] = 0.0
    return out


def resample(keypoints, frames=len(preprocess.GRID48)):
    """A whole repetition [T, 17, 3] linearly resampled to the 48-frame window."""
    source = np.linspace(0.0, 1.0, len(keypoints))
    target = np.linspace(0.0, 1.0, frames)
    flat = keypoints.reshape(len(keypoints), -1)
    return np.stack([np.interp(target, source, flat[:, k]) for k in range(flat.shape[1])], axis=1).reshape(frames, 17, 3)


def read(path):
    return np.loadtxt(path, delimiter=",").reshape(-1, 22, 3)


def repetition(movement, subject, episode, correct):
    """One repetition as a normalised window [48, 17, 3], and its absolute Kinect joints [T, 22, 3] (for checks)."""
    folder = EXTRACTED / ("Segmented Movements" if correct else "Incorrect Segmented Movements") / "Kinect"
    suffix = "" if correct else "_inc"
    stem = f"m{movement:02d}_s{subject:02d}_e{episode:02d}"
    joints = absolute(read(folder / "Positions" / f"{stem}_positions{suffix}.txt"), read(folder / "Angles" / f"{stem}_angles{suffix}.txt"))
    window, torso = preprocess.normalise_2d(resample(to_coco(project(joints))), "right")
    return window, joints, torso


def build_windows():
    """Every repetition's window; cached. Repetitions whose files are missing or whose torso can't be measured are listed, not scored."""
    windows, rows, skipped = [], [], []
    for correct in (True, False):
        for movement in MOVEMENTS:
            for subject in SUBJECTS:
                for episode in range(1, 11):
                    try:
                        window, _, torso = repetition(movement, subject, episode, correct)
                    except FileNotFoundError:
                        skipped.append((movement, subject, episode, correct, "missing"))
                        continue
                    if not np.isfinite(torso) or not np.isfinite(window[..., :2][window[..., 2] > 0]).all():
                        skipped.append((movement, subject, episode, correct, "not finite"))
                        continue
                    windows.append(window)
                    rows.append((movement, subject, episode, int(correct)))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, windows=np.array(windows), rows=np.array(rows), skipped=json.dumps(skipped))
    log(f"windows: {len(windows)}, skipped {len(skipped)}")
    return skipped


# ---------------------------------------------------------------- evaluation

def enrolment(movement, subject, episodes):
    """The 5 correct repetitions enrolled for one subject and movement: a random choice seeded by (movement, subject), base seed 0."""
    rng = np.random.default_rng([SEED, movement, subject])
    return sorted(rng.choice(sorted(episodes), ENROL, replace=False).tolist())


def auc(y, score):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else float("nan")


def bootstrap(values, seed=SEED, resamples=BOOTSTRAP):
    """95% CI of the mean of per-subject values, resampling subjects."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = [np.mean(values[rng.integers(0, len(values), len(values))]) for _ in range(resamples)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


REFIT_COMPONENTS = {"b2": 160, "a": 240}             # the frozen fits' counts (frozen.SETTINGS)


def refit(kind, train):
    """A or B2 with its whitened PCA (its normal-variation model) refitted on UI-PRMD correct repetitions of other subjects, with the same
    class and component count as the frozen fit (frozen.py: B2 = PCAMahalanobis(160), A = upper_part(240))."""
    from courtvision.pose import baselines, upper
    scorer = baselines.PCAMahalanobis(REFIT_COMPONENTS["b2"]) if kind == "b2" else upper.upper_part(REFIT_COMPONENTS["a"])
    return scorer.fit(train, None)


def subject_aucs(score_fn, data, rows):
    """{movement: {subject: AUC}} for one scorer: per subject and movement, enrol 5 correct, score the other correct and every incorrect."""
    out = {}
    for movement in MOVEMENTS:
        for subject in SUBJECTS:
            mine = (rows[:, 0] == movement) & (rows[:, 1] == subject)
            correct = mine & (rows[:, 3] == 1)
            enrolled = enrolment(movement, subject, rows[correct, 2])
            refs = mine & (rows[:, 3] == 1) & np.isin(rows[:, 2], enrolled)
            queries = mine & ~refs
            distances = np.asarray(score_fn(data[queries], data[refs], subject), float)
            out.setdefault(movement, {})[subject] = auc(rows[queries, 3] == 0, distances)
    return out


def summarise(per_movement):
    """Per group: each subject's mean over the group's movements, then the mean over subjects with a bootstrap CI; plus per movement."""
    groups = {}
    for group, movements in GROUPS.items():
        per_subject = [float(np.mean([per_movement[m][s] for m in movements])) for s in SUBJECTS]
        groups[group] = {"mean_auc": float(np.mean(per_subject)), "ci": bootstrap(per_subject), "per_subject": per_subject}
    return {"groups": groups, "per_movement": {MOVEMENTS[m]: float(np.mean(list(v.values()))) for m, v in per_movement.items()}}


def evaluate():
    from courtvision.pose import frozen, threads
    fits = frozen.load(list(FROZEN))
    data = np.load(CACHE, allow_pickle=False)
    windows, rows = data["windows"], data["rows"]
    results = {"preregistered": "docs/pose_plan.md, UI-PRMD transfer test (16 Nov)", "repetitions": int(len(rows)),
               "skipped": json.loads(str(data["skipped"])), "scorers": {}}
    with threads.freeze_threads():
        for name in FROZEN:
            per_movement = subject_aucs(lambda queries, refs, subject, fit=fits[name]: fit.score(queries, refs), windows, rows)
            results["scorers"][name] = summarise(per_movement)
            log(f"{name}: " + ", ".join(f"{g} {v['mean_auc']:.3f} {[round(c, 3) for c in v['ci']]}" for g, v in results["scorers"][name]["groups"].items()))
        for label, kind in REFIT.items():
            models = {}
            for subject in SUBJECTS:
                train = windows[(rows[:, 1] != subject) & (rows[:, 3] == 1)]
                models[subject] = refit(kind, train)
            per_movement = subject_aucs(lambda queries, refs, subject: models[subject].score(queries, refs), windows, rows)
            results["scorers"][label] = summarise(per_movement)
            log(f"{label}: " + ", ".join(f"{g} {v['mean_auc']:.3f}" for g, v in results["scorers"][label]["groups"].items()))
    a = results["scorers"]["A"]["groups"]
    for name, row in results["scorers"].items():
        for group, value in row["groups"].items():
            difference = np.array(value["per_subject"]) - np.array(a[group]["per_subject"])
            value["vs_A"] = {"mean_difference": float(difference.mean()), "ci": bootstrap(difference)}
    primary = results["scorers"][PRIMARY[0]]["groups"][PRIMARY[1]]
    results["decision"] = {"rule": f"transfers if frozen V1 upper's mean AUC over the upper-limb movements has a 95% CI lower bound above {BAR}",
                           "primary": {"scorer": PRIMARY[0], "group": PRIMARY[1], "ci_lower": primary["ci"][0], "transfers": bool(primary["ci"][0] > BAR)},
                           "secondary": [{"scorer": s, "group": g, "ci_lower": results["scorers"][s]["groups"][g]["ci"][0],
                                          "passes": bool(results["scorers"][s]["groups"][g]["ci"][0] > BAR)} for s, g in SECONDARY]}
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)
    log(f"decision: transfers = {results['decision']['primary']['transfers']} (CI lower {primary['ci'][0]:.3f})")
    return results


BONES = [(8, 9), (9, 10), (12, 13), (13, 14), (15, 16), (16, 17), (19, 20), (20, 21), (8, 12), (15, 19), (1, 3), (3, 5)]    # 1-based Kinect


def proportions(joints):
    """A repetition's mean 3D bone lengths over its trunk length (waist-chest + chest-head): static body shape, no motion."""
    lengths = np.array([np.linalg.norm(joints[:, a - 1] - joints[:, b - 1], axis=1).mean() for a, b in BONES])
    return lengths / lengths[-2:].sum()


def session_check():
    """POST-HOC diagnostic, not pre-registered (added 16 Nov after the one run): the test's design, but the score is the distance of a
    repetition's static body proportions from the enrolment's mean, in units of the enrolment's spread. A high AUC means correct and incorrect
    recordings differ in the Kinect skeleton fit itself, so part of any scorer's AUC can come from that, not from the movement."""
    rows, features = [], []
    for movement in MOVEMENTS:
        for subject in SUBJECTS:
            for correct in (True, False):
                for episode in range(1, 11):
                    _, joints, _ = repetition(movement, subject, episode, correct)
                    rows.append((movement, subject, episode, int(correct)))
                    features.append(proportions(joints))
    rows, features = np.array(rows), np.array(features)

    def score(queries, refs, subject):
        return np.linalg.norm((queries - refs.mean(axis=0)) / (refs.std(axis=0) + 1e-6), axis=1)

    summary = summarise(subject_aucs(score, features, rows))
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    results["post_hoc_body_proportions"] = {
        "note": "not pre-registered; added after the one run, as a check of what the AUCs can rest on",
        "groups": {group: {"mean_auc": value["mean_auc"], "ci": value["ci"]} for group, value in summary["groups"].items()},
        "per_movement": summary["per_movement"]}
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    log("post-hoc body proportions: " + ", ".join(f"{g} {v['mean_auc']:.3f}" for g, v in summary["groups"].items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["download", "windows", "evaluate", "session-check", "all"])
    args = parser.parse_args()
    if args.step in ("download", "all"):
        download()
    if args.step in ("windows", "all"):
        build_windows()
    if args.step in ("evaluate", "all"):
        evaluate()
    if args.step in ("session-check", "all"):
        session_check()


if __name__ == "__main__":
    main()
