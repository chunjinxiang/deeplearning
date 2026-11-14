"""Load SPL Open Data free-throw trials (3D motion capture).

Units, checked against all 583 files at commit a3f9cffbde917b1e1747cedd6ec25dfab18c6051
and the dataset README:
- Joints and ball: feet, court coordinates with the origin at the court centre, z up.
- ``time``: integer milliseconds from the first frame, truncated:
  ``time == floor(frame * 1000 / sampling_rate)``. ``SPLTrial.times`` is ``time / 1000``
  seconds, so it is within 1 ms of ``frame / sampling_rate``. Sessions differ in frame
  rate (2024-08-28: 30 fps, 2025-12-18: 60 fps).
- ``landing_x``, ``landing_y``: inches on the 10 ft hoop plane, origin at the front of the hoop.
- ``entry_angle``: degrees from horizontal.

Missing joints are ``[null, null, null]`` in the files (the 2024 session has no finger joints)
and missing ball positions are ``NaN``. Both stay NaN here; nothing is filled or dropped.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# All SPL joint names, in the order they appear in each frame of the files.
SPL_JOINTS = (
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_BIG_TOE", "LEFT_SMALL_TOE", "LEFT_HEEL", "RIGHT_BIG_TOE", "RIGHT_SMALL_TOE", "RIGHT_HEEL",
    *(f"{side}_{finger}_FINGER_{part}"
      for side in ("LEFT", "RIGHT")
      for finger, parts in (("FIRST", ("CMC", "MCP", "IP", "DISTAL")),
                            ("SECOND", ("MCP", "PIP", "DIP", "DISTAL")),
                            ("THIRD", ("MCP", "PIP", "DIP", "DISTAL")),
                            ("FOURTH", ("MCP", "PIP", "DIP", "DISTAL")),
                            ("FIFTH", ("MCP", "PIP", "DIP", "DISTAL")))
      for part in parts),
    "LEFT_THUMB", "LEFT_PINKY", "RIGHT_THUMB", "RIGHT_PINKY", "MID_HIP", "NECK",
)

# The 17 COCO keypoints in standard COCO order. SPL uses the same names in upper case.
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
COCO17_TO_SPL = {name: name.upper() for name in COCO17}
COCO17_INDEX = tuple(SPL_JOINTS.index(COCO17_TO_SPL[name]) for name in COCO17)


@dataclass(frozen=True)
class SPLTrial:
    participant: str
    session: str          # trial_date, e.g. "2025-12-18"
    trial_id: str         # e.g. "T0001"
    sampling_rate: int    # frames per second
    times: np.ndarray     # [T] seconds from the first frame
    joints: np.ndarray    # [T, 69, 3] feet, SPL_JOINTS order, NaN where missing
    ball: np.ndarray      # [T, 3] feet, NaN where missing
    result: str           # "made" or "missed"
    entry_angle: float    # degrees
    landing_x: float      # inches
    landing_y: float      # inches

    @property
    def n_frames(self):
        return len(self.times)

    def coco17(self):
        """Joints [T, 17, 3] in COCO17 order."""
        return self.joints[:, COCO17_INDEX]


def _xyz(value):
    """One [x, y, z] position; None or missing components become NaN."""
    if value is None:
        return [np.nan] * 3
    return [np.nan if v is None else v for v in value]


def load_trial(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    fps = raw["sampling_rate"]
    frames = raw["tracking"]
    numbers = np.array([f["frame"] for f in frames], dtype=int)
    milliseconds = np.array([f["time"] for f in frames], dtype=float)
    if len(frames) < 2 or not np.all(np.diff(numbers) == 1):
        raise ValueError(f"{path}: frames are missing or out of order.")
    expected = (numbers - numbers[0]) * 1000 / fps
    if not np.all(np.abs((milliseconds - milliseconds[0]) - expected) < 1):
        raise ValueError(f"{path}: time is not milliseconds at {fps} fps.")
    unknown = set().union(*(f["data"]["player"] for f in frames)) - set(SPL_JOINTS)
    if unknown:
        raise ValueError(f"{path}: unknown joint names {sorted(unknown)}.")

    joints = np.array([[_xyz(f["data"]["player"].get(name)) for name in SPL_JOINTS]
                       for f in frames], dtype=float)
    ball = np.array([_xyz(f["data"].get("ball")) for f in frames], dtype=float)
    return SPLTrial(
        participant=raw["participant_id"], session=raw["trial_date"], trial_id=raw["trial_id"],
        sampling_rate=fps, times=(milliseconds - milliseconds[0]) / 1000, joints=joints, ball=ball,
        result=raw["result"], entry_angle=raw["entry_angle"],
        landing_x=raw["landing_x"], landing_y=raw["landing_y"],
    )


def load_trial_table(root):
    """One row per trial file under root (searched recursively)."""
    root = Path(root)
    paths = sorted(root.rglob("BB_FT_*.json"))
    if not paths:
        raise FileNotFoundError(f"No SPL trial files under {root}.")
    rows = []
    for path in paths:
        trial = load_trial(path)
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "session": trial.session,
            "participant": trial.participant,
            "trial_id": trial.trial_id,
            "result": trial.result,
            "entry_angle": trial.entry_angle,
            "landing_x": trial.landing_x,
            "landing_y": trial.landing_y,
            "fps": trial.sampling_rate,
            "n_frames": trial.n_frames,
            "duration_s": float(trial.times[-1] - trial.times[0]),
            "coco17_complete_fraction": float(np.isfinite(trial.coco17()).all(axis=(1, 2)).mean()),
            "ball_valid_frames": int(np.isfinite(trial.ball).all(axis=1).sum()),
        })
    return (pd.DataFrame(rows)
            .sort_values(["session", "participant", "trial_id"], ignore_index=True))
