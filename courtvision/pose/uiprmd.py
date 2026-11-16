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
            if not correct.any():                           # Vicon has no m03 for subject 3; Kinect has every combination
                continue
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


# ---------------------------------------------------------------- re-test with a confound gate (pre-registered 16 Nov, docs/pose_plan.md)

RETEST_JSON = ROOT / "data/pose/uiprmd_retest_results.json"
RETEST_CACHE = ROOT / "outputs/pose/uiprmd/retest_windows.npz"
VICON = ["LFHD", "RFHD", "LBHD", "RBHD", "C7", "T10", "CLAV", "STRN", "RBAK", "LSHO", "LUPA", "LELB", "LFRM", "LWRA", "LWRB", "LFIN",
         "RSHO", "RUPA", "RELB", "RFRM", "RWRA", "RWRB", "RFIN", "LASI", "RASI", "LPSI", "RPSI", "LTHI", "LKNE", "LTIB", "LANK", "LHEE",
         "LTOE", "RTHI", "RKNE", "RTIB", "RANK", "RHEE", "RTOE"]                   # paper Table 2 order
COCO_FROM_VICON = {0: ("LFHD", "RFHD"), 5: ("LSHO",), 6: ("RSHO",), 7: ("LELB",), 8: ("RELB",), 9: ("LWRA", "LWRB"), 10: ("RWRA", "RWRB"),
                   11: ("LASI", "LPSI"), 12: ("RASI", "RPSI"), 13: ("LKNE",), 14: ("RKNE",), 15: ("LANK",), 16: ("RANK",)}
CAMERA_DISTANCE_MM, CAMERA_HEIGHT_MM = 3000.0, 1300.0
KINECT_CAMERA_CM, KINECT_CAMERA_HEIGHT = 300.0, "chest"


def marker(points, *names):
    """Mean of the named markers, [..., 3]."""
    return np.mean([points[..., VICON.index(name), :] for name in names], axis=0)


def vicon_segments(points):
    """[T, 39, 3] markers -> the pre-registered segment lengths over the trunk, averaged over the repetition."""
    def length(a, b):
        return np.linalg.norm(a - b, axis=-1).mean()
    wrist = {side: marker(points, f"{side}WRA", f"{side}WRB") for side in "LR"}
    segments = [length(marker(points, f"{s}SHO"), marker(points, f"{s}ELB")) for s in "LR"]
    segments += [length(marker(points, f"{s}ELB"), wrist[s]) for s in "LR"]
    segments += [length(marker(points, f"{s}ASI"), marker(points, f"{s}KNE")) for s in "LR"]
    segments += [length(marker(points, f"{s}KNE"), marker(points, f"{s}ANK")) for s in "LR"]
    segments += [length(marker(points, "LSHO"), marker(points, "RSHO")), length(marker(points, "LASI"), marker(points, "RASI"))]
    trunk = length(marker(points, "C7"), marker(points, "T10")) + length(marker(points, "CLAV"), marker(points, "LASI", "RASI"))
    return np.array(segments) / trunk


def read_vicon(movement, subject, episode, correct):
    folder = EXTRACTED / ("Segmented Movements" if correct else "Incorrect Segmented Movements") / "Vicon" / "Positions"
    stem = f"m{movement:02d}_s{subject:02d}_e{episode:02d}_positions{'' if correct else '_inc'}.txt"
    return np.loadtxt(folder / stem, delimiter=",").reshape(-1, 39, 3)


def each_repetition():
    for movement in MOVEMENTS:
        for subject in SUBJECTS:
            for correct in (True, False):
                for episode in range(1, 11):
                    yield movement, subject, episode, correct


def canonical(joints, lengths):
    """Kinect joints [T, 22, 3] with every bone's direction kept and its length set to ``lengths`` [22] (per subject), root at the origin."""
    out = np.zeros_like(joints)
    for joint in range(2, 23):
        parent = PARENT[joint]
        bone = joints[:, joint - 1] - joints[:, parent - 1]
        direction = bone / np.maximum(np.linalg.norm(bone, axis=-1, keepdims=True), 1e-9)
        out[:, joint - 1] = out[:, parent - 1] + direction * lengths[joint - 1]
    return out


def bone_lengths(joints):
    return np.array([np.zeros(len(joints))] + [np.linalg.norm(joints[:, j - 1] - joints[:, PARENT[j] - 1], axis=-1) for j in range(2, 23)]).T


def kinect_canonical_joints():
    """{repetition key: canonical joints}: per subject, each bone's median length across ALL that subject's repetitions, correct and incorrect."""
    raw = {}
    for movement, subject, episode, correct in each_repetition():
        _, joints, _ = repetition(movement, subject, episode, correct)
        raw[(movement, subject, episode, correct)] = joints
    medians = {s: np.median(np.concatenate([bone_lengths(j) for k, j in raw.items() if k[1] == s]), axis=0) for s in SUBJECTS}
    return {key: canonical(joints, medians[key[1]]) for key, joints in raw.items()}


def gate_passes(ci):
    """The pre-registered condition: the CI includes 0.5, or its upper bound is below 0.6."""
    return bool(ci[0] <= 0.5 <= ci[1] or ci[1] < BAR)


def control(features, rows):
    """The static-proportions control: the scorers' design on per-repetition proportions; all-movement subject means with a bootstrap CI."""
    def score(queries, refs, subject):
        return np.linalg.norm((queries - refs.mean(axis=0)) / (refs.std(axis=0) + 1e-6), axis=1)
    per_movement = subject_aucs(score, features, rows)
    per_subject = [float(np.nanmean([per_movement[m][s] for m in MOVEMENTS if s in per_movement.get(m, {})])) for s in SUBJECTS]
    return {"mean_auc": float(np.mean(per_subject)), "ci": bootstrap(per_subject), "per_subject": per_subject,
            "per_movement": {MOVEMENTS[m]: float(np.nanmean(list(v.values()))) for m, v in per_movement.items()}}


def vicon_window(points, camera):
    """[T, 39, 3] markers -> a normalised COCO window through the fixed virtual camera."""
    centre, right, up, forward = camera
    coco = np.zeros((len(points), 17, 3))
    for index, names in COCO_FROM_VICON.items():
        p = marker(points, *names) - centre
        depth = p @ forward
        coco[:, index, 0], coco[:, index, 1], coco[:, index, 2] = (p @ right) / depth, -(p @ up) / depth, 1.0
    window, torso = preprocess.normalise_2d(resample(coco), "right")
    return window, torso


def vicon_camera(points_by_key):
    """One fixed camera for every repetition: horizontal, looking at the mean pelvis position, from 3 m along the mean facing direction."""
    pelvis = np.mean([marker(p, "LASI", "RASI", "LPSI", "RPSI").mean(axis=0) for p in points_by_key.values()], axis=0)
    facing = np.mean([(marker(p, "LFHD", "RFHD") - marker(p, "LBHD", "RBHD")).mean(axis=0) for p in points_by_key.values()], axis=0)
    facing = np.array([facing[0], facing[1], 0.0]) / np.linalg.norm(facing[:2])
    position = np.array([pelvis[0], pelvis[1], CAMERA_HEIGHT_MM]) + CAMERA_DISTANCE_MM * facing
    forward = -facing
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    return position, right, up, forward


def retest_control():
    """Data choice and gate, as pre-registered: the Vicon control decides the data; the control on the chosen data decides the gate."""
    rows, features, points = [], [], {}
    for key in each_repetition():
        try:
            p = read_vicon(*key)
        except FileNotFoundError:
            continue
        points[key] = p
        rows.append((key[0], key[1], key[2], int(key[3])))
        features.append(vicon_segments(p))
    vicon = control(np.array(features), np.array(rows))
    results = {"preregistered": "docs/pose_plan.md, UI-PRMD re-test with a confound gate (16 Nov)",
               "control_vicon": {"repetitions": len(rows), **vicon}}
    if gate_passes(vicon["ci"]):
        results["data"], chosen = "vicon", vicon
    else:
        joints = kinect_canonical_joints()
        keys = list(joints)
        chosen = control(np.array([proportions(joints[k]) for k in keys]), np.array([(k[0], k[1], k[2], int(k[3])) for k in keys]))
        results["data"], results["control_kinect_canonical"] = "kinect-canonical", {"repetitions": len(keys), **chosen}
    results["gate"] = {"rule": "the static-proportions control on the chosen data has a CI including 0.5 or an upper bound below 0.6",
                       "ci": chosen["ci"], "passes": gate_passes(chosen["ci"])}
    if not results["gate"]["passes"]:
        results["verdict"] = "inconclusive due to a recording confound: no scorer result is computed or claimed"
    RETEST_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"Vicon control {vicon['mean_auc']:.3f} {[round(c, 3) for c in vicon['ci']]} -> data {results['data']}; gate passes {results['gate']['passes']}")
    if results["gate"]["passes"]:
        build_retest_windows(results["data"], points)
    return results


def build_retest_windows(data, points):
    windows, rows = [], []
    if data == "vicon":
        camera = vicon_camera(points)
        for key, p in points.items():
            window, torso = vicon_window(p, camera)
            if np.isfinite(torso):
                windows.append(window), rows.append((key[0], key[1], key[2], int(key[3])))
    else:
        for key, joints in kinect_canonical_joints().items():
            chest = np.median(joints[:, 2, 1])
            window, torso = preprocess.normalise_2d(resample(to_coco(project(joints - [0.0, chest, KINECT_CAMERA_CM]))), "right")
            if np.isfinite(torso):
                windows.append(window), rows.append((key[0], key[1], key[2], int(key[3])))
    RETEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RETEST_CACHE, windows=np.array(windows), rows=np.array(rows))
    log(f"re-test windows ({data}): {len(windows)}")


def retest():
    """The scorers, once, on the chosen data; refuses to run unless the gate has passed."""
    from courtvision.pose import frozen, threads
    results = json.loads(RETEST_JSON.read_text(encoding="utf-8"))
    if not results["gate"]["passes"]:
        raise RuntimeError("the confound gate failed: UI-PRMD is inconclusive and no scorer result is computed")
    fits = frozen.load(list(FROZEN))
    data = np.load(RETEST_CACHE)
    windows, rows = data["windows"], data["rows"]
    results["repetitions_scored"] = int(len(rows))
    results["scorers"] = {}
    with threads.freeze_threads():
        for name in FROZEN:
            results["scorers"][name] = summarise_available(subject_aucs(lambda q, r, s, fit=fits[name]: fit.score(q, r), windows, rows))
        for label, kind in REFIT.items():
            models = {s: refit(kind, windows[(rows[:, 1] != s) & (rows[:, 3] == 1)]) for s in SUBJECTS}
            results["scorers"][label] = summarise_available(subject_aucs(lambda q, r, s: models[s].score(q, r), windows, rows))
    a = results["scorers"]["A"]["groups"]
    for row in results["scorers"].values():
        for group, value in row["groups"].items():
            difference = np.array(value["per_subject"]) - np.array(a[group]["per_subject"])
            value["vs_A"] = {"mean_difference": float(difference.mean()), "ci": bootstrap(difference)}
    primary = results["scorers"][PRIMARY[0]]["groups"][PRIMARY[1]]
    results["decision"] = {"primary": {"scorer": PRIMARY[0], "group": PRIMARY[1], "ci_lower": primary["ci"][0], "transfers": bool(primary["ci"][0] > BAR)},
                           "secondary": [{"scorer": s, "group": g, "ci_lower": results["scorers"][s]["groups"][g]["ci"][0],
                                          "passes": bool(results["scorers"][s]["groups"][g]["ci"][0] > BAR)} for s, g in SECONDARY]}
    RETEST_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, row in results["scorers"].items():
        log(f"{name}: " + ", ".join(f"{g} {v['mean_auc']:.3f} {[round(c, 3) for c in v['ci']]}" for g, v in row["groups"].items()))
    log(f"decision: transfers = {results['decision']['primary']['transfers']} (CI lower {primary['ci'][0]:.3f})")
    return results


def summarise_available(per_movement):
    """As ``summarise``, with each subject's group mean over the movements that subject has (Vicon lacks m03 for subject 3)."""
    groups = {}
    for group, movements in GROUPS.items():
        per_subject = [float(np.mean([per_movement[m][s] for m in movements if s in per_movement.get(m, {})])) for s in SUBJECTS]
        groups[group] = {"mean_auc": float(np.mean(per_subject)), "ci": bootstrap(per_subject), "per_subject": per_subject}
    return {"groups": groups, "per_movement": {MOVEMENTS[m]: float(np.mean(list(v.values()))) for m, v in per_movement.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["download", "windows", "evaluate", "session-check", "retest-control", "retest", "all"])
    args = parser.parse_args()
    if args.step in ("download", "all"):
        download()
    if args.step in ("windows", "all"):
        build_windows()
    if args.step in ("evaluate", "all"):
        evaluate()
    if args.step in ("session-check", "all"):
        session_check()
    if args.step == "retest-control":                       # the re-test: data choice and gate first, then (only if it passes) the scorers
        retest_control()
    if args.step == "retest":
        retest()


if __name__ == "__main__":
    main()
