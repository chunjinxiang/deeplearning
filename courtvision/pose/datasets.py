"""Model-ready pose sequences and leave-one-player-out splits.

- outputs/pose/sequences/spl_3d.npz: [N, 48, 17, 3] facing-normalised SPL sequences with metadata.
- outputs/pose/sequences/own_2d.npz: [N, 48, 17, 3] (x, y, confidence) normalised own-footage
  sequences for ``training_shots`` with metadata.
- data/pose/splits_lopo.json: one fold per SPL participant (both P0001 sessions together), with
  the validation player taken from the training players; own footage listed separately by
  recording for later adaptation and tests.

Usage: python -m courtvision.pose.datasets
"""
import argparse
import json

import numpy as np
import pandas as pd

from courtvision.pose import preprocess, release, spl
from courtvision.pose.extract import OUT as KEYPOINTS
from courtvision.pose.shot_index import ROOT, training_shots

SEQUENCES = ROOT / "outputs/pose/sequences"
SPLITS = ROOT / "data/pose/splits_lopo.json"
SPL_ROOT = ROOT / "data/raw/spl_pose"
MAX_MISSING_FRAMES = 0.1        # reject a sequence if more than 10% of its 48 frames are incomplete
SPL_HAND = "right"              # every SPL participant shoots right-handed (pose_01 section 3.1)
KNOWN_HAND = {"red": "right", "navy": "left"}
OWN_RELEASE_OFFSET = 0          # frames added to the detected own-footage release (release check)


def incomplete_fraction(sequence):
    return float(np.isnan(sequence[..., :2]).any(axis=(1, 2)).mean())


def spl_sequence(trial):
    """(normalised [48, 17, 3], info) for an SPLTrial, or (None, rejection reason)."""
    found = release.ball_release(trial)
    if not found.found:
        return None, f"no release: {found.reason}"
    raw = preprocess.window(trial.times, trial.coco17(), found.time)
    missing = incomplete_fraction(raw)
    if missing > MAX_MISSING_FRAMES:
        return None, f"{missing:.0%} of window frames incomplete"
    sequence, torso = preprocess.normalise_3d(raw, SPL_HAND)
    hip_height = preprocess.at_release(preprocess.mid_hip(preprocess.face_forward(raw)))[2]
    return sequence, {"release_time": found.time, "torso_ft": torso, "hip_height_ft": hip_height}


def to_feet(sequence, torso_ft, hip_height_ft):
    """Undo the scaling of a facing-normalised SPL sequence (for virtual cameras): feet, z from the floor."""
    return sequence * torso_ft + [0.0, 0.0, hip_height_ft]


def own_sequence(shot, offset=OWN_RELEASE_OFFSET, keypoints_dir=KEYPOINTS):
    """(normalised [48, 17, 3], info) for a shot-index row, or (None, rejection reason)."""
    hand = KNOWN_HAND.get(shot.player_id)
    if hand is None:
        return None, "no confirmed player_id"
    data = np.load(keypoints_dir / f"{shot.shot_uid}.npz")
    frames, times = data["frame_indices"], data["times"]
    found = release.own_shot_release(frames, times, data["keypoints"], shot.start_frame, shot.end_frame, side=hand)
    if not found.found:
        return None, f"no release: {found.reason}"
    index = int(np.clip(found.frame + offset, 0, len(frames) - 1))
    raw = preprocess.window(times, data["keypoints"], times[index])
    missing = incomplete_fraction(raw)
    if missing > MAX_MISSING_FRAMES:
        return None, f"{missing:.0%} of window frames incomplete"
    sequence, torso = preprocess.normalise_2d(raw, hand)
    if not np.isfinite(torso):
        return None, "torso not visible"
    return sequence, {"release_frame": int(frames[index]), "torso_px": torso}


def build_spl():
    sequences, rows, rejected = [], [], []
    for path in sorted(SPL_ROOT.rglob("BB_FT_*.json")):
        trial = spl.load_trial(path)
        sequence, info = spl_sequence(trial)
        ids = {"participant": trial.participant, "session": trial.session, "trial_id": trial.trial_id}
        if sequence is None:
            rejected.append({**ids, "reason": info})
            continue
        sequences.append(sequence)
        rows.append({**ids, "result": trial.result, "entry_angle": trial.entry_angle,
                     "landing_x_in": trial.landing_x, "landing_y_in": trial.landing_y, **info})
    return np.array(sequences), pd.DataFrame(rows), pd.DataFrame(rejected, columns=["participant", "session", "trial_id", "reason"])


def build_own():
    sequences, rows, rejected = [], [], []
    for shot in training_shots().itertuples():
        sequence, info = own_sequence(shot)
        ids = {"shot_uid": shot.shot_uid, "recording_id": shot.recording_id, "player_id": shot.player_id}
        if sequence is None:
            rejected.append({**ids, "reason": info})
            continue
        sequences.append(sequence)
        rows.append({**ids, "video_id": shot.video_id, "outcome": shot.outcome, **info})
    return np.array(sequences), pd.DataFrame(rows), pd.DataFrame(rejected, columns=["shot_uid", "recording_id", "player_id", "reason"])


def save(path, sequences, metadata):
    columns = {name: (metadata[name].to_numpy(float) if metadata[name].dtype.kind in "if"
                      else metadata[name].astype(str).to_numpy(dtype=str)) for name in metadata.columns}
    np.savez_compressed(path, sequences=sequences.astype(np.float32), **columns)


def load(name):
    """(sequences, metadata DataFrame) from outputs/pose/sequences/<name>.npz."""
    data = np.load(SEQUENCES / f"{name}.npz")
    return data["sequences"], pd.DataFrame({k: data[k] for k in data.files if k != "sequences"})


def lopo_splits(spl_metadata, own_metadata):
    """Leave-one-player-out folds over SPL participants; own footage kept apart by recording."""
    players = sorted(spl_metadata.participant.unique())
    trials = spl_metadata.groupby("participant").size().to_dict()
    folds = []
    for i, test in enumerate(players):
        others = players[i + 1:] + players[:i]                   # rotate so every player validates once
        parts = {"test": [test], "validation": [others[0]], "train": sorted(others[1:])}
        folds.append({"fold": i, **parts, "trials": {name: int(sum(trials[p] for p in members))
                                                     for name, members in parts.items()}})
    own = {recording: sorted(group.shot_uid) for recording, group in own_metadata.groupby("recording_id")}
    return {"unit": "participant (both P0001 sessions always together)",
            "validation_rule": "the player after the test player, in ID order, among the training players",
            "trials_per_participant": {p: int(n) for p, n in trials.items()},
            "folds": folds,
            "own": {"note": "own footage is never part of an SPL fold; kept by recording for adaptation and tests",
                    "recordings": own}}


def fold_rows(metadata, fold, part):
    """Row indices of ``metadata`` belonging to one part of a fold."""
    return np.flatnonzero(metadata.participant.isin(fold[part]).to_numpy())


def rebuild_own():
    """Rebuild only own_2d.npz, keeping the first earlier version as own_2d_wristrule.npz. SPL and the splits stay."""
    path, before = SEQUENCES / "own_2d.npz", SEQUENCES / "own_2d_wristrule.npz"
    if not before.is_file():
        path.replace(before)
    own_seq, own_meta, own_rejected = build_own()
    save(path, own_seq, own_meta)
    print(f"Own: {own_seq.shape} kept, {len(own_rejected)} rejected")
    if len(own_rejected):
        print(own_rejected.to_string(index=False))


def main():
    SEQUENCES.mkdir(parents=True, exist_ok=True)
    spl_seq, spl_meta, spl_rejected = build_spl()
    own_seq, own_meta, own_rejected = build_own()
    save(SEQUENCES / "spl_3d.npz", spl_seq, spl_meta)
    save(SEQUENCES / "own_2d.npz", own_seq, own_meta)
    splits = lopo_splits(spl_meta, own_meta)
    SPLITS.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"SPL: {spl_seq.shape} kept, {len(spl_rejected)} rejected")
    print(f"Own: {own_seq.shape} kept, {len(own_rejected)} rejected")
    for name, rejected in (("SPL", spl_rejected), ("own", own_rejected)):
        if len(rejected):
            print(f"\n{name} rejections:\n{rejected.to_string(index=False)}")
    print("\n" + pd.DataFrame(splits["folds"]).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-only", action="store_true", help="rebuild own_2d.npz only")
    rebuild_own() if parser.parse_args().own_only else main()
