"""Live association helpers for a dashboard that follows one selected shooter (written for the integration team's live dashboard,
which only needs to call them). Nothing here scores a shot or touches a frozen file.

- ``ShooterTracker``: follows the selected person from frame to frame and, after a short loss (up to ``REFIND_S``), re-finds them by
  torso colour with the pose app's own signature, distance and thresholds (app/pose/engine.py), instead of dropping the selection.
  It refuses when two candidates are too close in colour.
- ``pose_release_in_window``: the ball-free release (``release.own_shot_release``) inside a shot's time window, at the stream's real frame
  rate, returning the release time or a plain-language reason.
- ``plausible_person``: drops "people" that can't be a player (court lines, lights): too small, the wrong shape, no body pose where pose
  ran, or too few confident
  joints. Thresholds from 16,169 frames of real shooters in old own footage (reserved clips excluded), each about half of the 0.5th
  percentile: box height 0.148 of the frame, height/width 1.35 (99.5th: 5.03), 12 joints at confidence 0.3, mean confidence 0.65.
- ``plain_reason``: every known failure as plain language with a hint for the user.
- ``pose_only_association``: when the ball-to-hand chain fails, accept a shot only if the tracked shooter has one unbroken selection
  around a pose release inside the shot's window and no other plausible person releases within ``OTHER_RELEASE_S``. Such a match is a
  "pose-only estimate", weaker evidence than the ball chain, and is labelled so.
"""
import numpy as np

from app.pose import engine
from courtvision.pose import extract, release

REFIND_S = 1.0                  # a lost shooter is searched for by colour this long, then the selection is dropped
POSE_MISSING_S = 1.0            # a tracked box with no body pose this long is not trusted as the shooter: the selection is dropped
AMBIGUITY_MARGIN = 0.15         # Bhattacharyya distance: two candidates closer than this to each other's match are refused
TRACK_IOU = 0.3                 # frame-to-frame match of the selected box (as the dashboard's own tracking)
PAIR_IOU = 0.2                  # a tracked box overlapping another person this much isn't trusted that frame (as the dashboard)
MIN_HEIGHT_SHARE = 0.075        # box height / frame height
SHAPE = (0.9, 7.5)              # box height / width
MIN_JOINTS = 6                  # joints at confidence JOINT_LEVEL or more
MIN_MEAN_CONF = 0.40
JOINT_LEVEL = 0.3
OTHER_RELEASE_S = 0.3           # another person releasing this close to the shooter makes a pose-only match ambiguous
WINDOW_BEFORE_S, WINDOW_AFTER_S, MAX_GAP_S = 1.0, 0.3, 0.2      # the scoring window and the largest gap allowed inside it

REASONS = {   # raw reason -> plain language with a hint
    # ball-to-hand chain (dashboard matching)
    "Accepted flight anchor is absent or has competing ball detections.": "The ball's flight wasn't tracked clearly: keep one ball in play and the basket in view.",
    "Accepted flight observations are too far apart in time.": "The ball was seen too rarely in flight: improve lighting or slow the replay.",
    "Competing ball detections make the release chain ambiguous.": "More than one ball near the shooter: keep other balls out of view while shooting.",
    "Fewer than two distinct near-hand observations connect to the accepted flight.": "The ball wasn't seen leaving the hand: keep the ball and shooting hand in view of the camera.",
    "Flight motion is implausibly discontinuous.": "The ball track jumped: keep one ball in play and avoid passes across the shot.",
    "No observed release chain across the gap to the accepted flight.": "The ball wasn't seen between the hand and its flight: keep the ball's path in view of the camera.",
    "Not enough accepted flight observations close to the estimated release.": "The ball wasn't tracked right after release: keep the ball's path in view of the camera.",
    "Shooting hand or torso disappeared during the release chain.": "The shooter was hidden during the release: keep the whole upper body in view.",
    "Shooting hand or torso is not clear at release.": "Shooter's hand or torso unclear at release: keep the upper body in view of the camera.",
    "The accepted ball track does not clearly separate from the shooting hand.": "The ball didn't clearly leave the shooter's hand: keep the shooting arm and ball in view.",
    "Tracked ball was not observed near the selected shooting hand.": "The ball wasn't seen at the shooter's hand: check the selected shooter and keep the ball in view.",
    "More than one selection matches this shot.": "Two selected people could have taken this shot: select the shooter once, before they shoot.",
    "No selected person with usable release evidence.": "No release seen from the selected shooter: select the shooter before they shoot and keep them in view.",
    # pose window (dashboard form feedback)
    "The full 1.0 s before / 0.3 s after release was not recorded.": "The shot wasn't seen from start to finish: keep the shooter in view from the load to the follow-through.",
    "Selection changed, pose disappeared, or frames were too sparse across the action.": "The shooter was lost during the shot: keep them in view, or lower the frame load.",
    "Too few confident upper-body and hip observations.": "Upper body unclear during the shot: keep the shooter's arms and hips in view of the camera.",
    "Incomplete normalised pose window.": "The shot's pose was incomplete: keep the shooter in view of the camera.",
    # ball-free release (courtvision.pose.release)
    "shoulder or wrist not visible": "Shooter's wrist or shoulder not visible at release: keep the shooting arm in view of the camera.",
    "wrist never above shoulder": "No shooting motion seen: the wrist never rose above the shoulder. Check the selected shooter and hand.",
    "elbow angle unavailable": "Shooting elbow not visible: keep the shooting arm in view of the camera.",
    "no extended elbow before the wrist peak": "No full arm extension seen at release: check the selected shooter and shooting hand.",
    # this module
    "too few pose frames": "Too few pose frames around the shot: keep the shooter selected and in view.",
    "another person released at the same time": "Another person moved like a shot at the same moment: select the shooter and shoot one at a time.",
    "no unbroken selection around the release": "The shooter was lost during the shot: keep them in view from the load to the follow-through.",
    "no body pose": "No body pose found in that box (a court line or light?): choose a person.",
    "pose missing": "Shooter lost: select again.",
}


def plain_reason(raw):
    """Plain language with a hint for a known failure; unknown text is passed through unchanged."""
    return REASONS.get(raw, raw)


def plausible_person(box, keypoints, frame_height, pose_checked=False):
    """(ok, reason). Box checks always; joint checks when ``keypoints`` [17, 3] is given. Without keypoints: rejected ("no body pose") if
    pose ran on this frame (``pose_checked``) and found none for the box, else accepted as "unverified"."""
    x1, y1, x2, y2 = (float(v) for v in box)
    high, wide = y2 - y1, x2 - x1
    if high <= 0 or wide <= 0 or high / frame_height < MIN_HEIGHT_SHARE:
        return False, "too small to be a player"
    if not SHAPE[0] <= high / wide <= SHAPE[1]:
        return False, "not person-shaped"
    if keypoints is None:
        return (False, "no body pose") if pose_checked else (True, "unverified")
    confidence = np.asarray(keypoints, float)[:, 2]
    if int((confidence >= JOINT_LEVEL).sum()) < MIN_JOINTS:
        return False, "too few body joints visible"
    if float(np.nanmean(confidence)) < MIN_MEAN_CONF:
        return False, "body joints too uncertain"
    return True, ""


def pose_release_in_window(times, keypoints, start_s, end_s, hand):
    """(release time, None) or (None, plain reason): the ball-free release of a [T, 17, 3] pose series inside [start_s, end_s], with
    frame numbers from the series' own frame rate (the search also covers 0.5 s before ``start_s``, as for own footage)."""
    times, keypoints = np.asarray(times, float), np.asarray(keypoints, float)
    if len(times) < 5:
        return None, plain_reason("too few pose frames")
    step = float(np.median(np.diff(times)))
    fps = 1.0 / step if step > 0 else 30.0
    frames = np.rint(times * fps).astype(int)
    found = release.own_shot_release(frames, times, keypoints, int(round(start_s * fps)), int(round(end_s * fps)),
                                     before=int(round(0.5 * fps)), side=hand)
    if not found.found:
        return None, plain_reason(found.reason)
    return float(found.time), None


class ShooterTracker:
    """Follows one selected person through per-frame people [(box [4], keypoints [17, 3] or None)]. ``update`` returns a dict with
    ``state`` ("tracking", "re-finding", "re-found", "ambiguous", "lost" or "idle"), ``box``, ``keypoints``, ``gap`` and ``reason`` (for "lost":
    "pose missing" when the tracked box had no body pose for more than ``POSE_MISSING_S``, else "not seen")."""

    def __init__(self, refind_s=REFIND_S, margin=AMBIGUITY_MARGIN):
        self.refind_s, self.margin = refind_s, margin
        self.refinds = []
        self.clear()

    def clear(self):
        self.box = self.keypoints = self.signature = None
        self.reference_height, self.lost_since, self.pending, self.streak = None, None, None, 0
        self.pose_missing_since = None

    def select(self, box, keypoints=None, frame=None, t=0.0):
        self.clear()
        self.box, self.keypoints = np.asarray(box, float), keypoints
        self.reference_height = engine.height(self.box)
        if keypoints is not None and frame is not None:
            self.signature = engine.torso_signature(frame, np.asarray(keypoints, float), self.box)
        return self.view("tracking", 0.0)

    def view(self, state, gap, reason=""):
        return {"state": state, "box": None if self.box is None else self.box.tolist(), "keypoints": self.keypoints, "gap": float(gap),
                "reason": reason}

    def learn(self, frame, box, keypoints, others):
        """The pose app's running torso colour, from clear frames where no one else overlaps the shooter."""
        if frame is None or keypoints is None or any(extract.box_iou(box[None], np.asarray(o, float)[None])[0, 0] > engine.OVERLAP_IOU for o in others):
            return
        signature = engine.torso_signature(frame, np.asarray(keypoints, float), box)
        if signature is None:
            return
        self.signature = signature if self.signature is None else (1 - engine.SIGNATURE_RATE) * self.signature + engine.SIGNATURE_RATE * signature
        self.reference_height = engine.height(box)

    def same_colour(self, frame, box, keypoints):
        """True if this person's torso colour matches the learned signature; False if it can't be checked."""
        if self.signature is None or frame is None or keypoints is None:
            return False
        signature = engine.torso_signature(frame, np.asarray(keypoints, float), np.asarray(box, float))
        return signature is not None and engine.colour_distance(self.signature, signature) <= engine.COLOUR_THRESHOLD

    def update(self, t, people, frame=None):
        if self.box is None:
            return self.view("idle", 0.0)
        people = [p for p in people if p[0] is not None and np.isfinite(np.asarray(p[0], float)).all()]
        boxes = [np.asarray(p[0], float) for p in people]
        overlaps = [float(extract.box_iou(self.box[None], b[None])[0, 0]) for b in boxes]
        order = np.argsort(overlaps)[::-1]
        k = int(order[0]) if len(boxes) else -1
        clear = len(boxes) and overlaps[k] >= TRACK_IOU and (len(boxes) == 1 or overlaps[k] - overlaps[order[1]] >= 0.15) and not any(
            extract.box_iou(boxes[k][None], b[None])[0, 0] > PAIR_IOU for i, b in enumerate(boxes) if i != k)
        if clear and self.lost_since is not None and not self.same_colour(frame, boxes[k], people[k][1]):
            clear = False                                    # after a loss, a box at the same place is not trusted without the colour
        if clear:
            refound = self.lost_since is not None
            if refound:
                self.refinds.append({"time": float(t), "gap_s": float(t - self.lost_since), "method": "overlap"})
            self.box, self.keypoints = boxes[k], people[k][1]
            if self.keypoints is not None:
                self.pose_missing_since = None
            elif self.pose_missing_since is None:
                self.pose_missing_since = t
            elif t - self.pose_missing_since > POSE_MISSING_S:
                missing = t - self.pose_missing_since
                self.clear()
                return self.view("lost", missing, "pose missing")
            self.learn(frame, self.box, self.keypoints, [b for i, b in enumerate(boxes) if i != k])
            self.lost_since, self.pending, self.streak = None, None, 0
            return self.view("re-found" if refound else "tracking", 0.0)
        if self.lost_since is None:
            self.lost_since, self.pending, self.streak = t, None, 0
        gap = t - self.lost_since
        if gap > self.refind_s or self.signature is None or frame is None:
            if gap > self.refind_s:
                self.clear()
                return self.view("lost", gap, "not seen")
            return self.view("re-finding", gap)
        last, allowed = engine.centre(self.box), (engine.REACQUIRE_HEIGHTS + engine.REACQUIRE_SPEED * gap) * self.reference_height
        candidates = []
        for j, (box, keypoints) in enumerate(people):
            box = np.asarray(box, float)
            if keypoints is None or not plausible_person(box, keypoints, frame.shape[0])[0] or any(
                    extract.box_iou(box[None], o[None])[0, 0] > PAIR_IOU for i, o in enumerate(boxes) if i != j):
                continue                                          # not a person, or the torso colour is mixed with someone else's
            signature = engine.torso_signature(frame, np.asarray(keypoints, float), box)
            if signature is None:
                continue
            distance = engine.colour_distance(self.signature, signature)
            ratio = engine.height(box) / self.reference_height
            moved = float(np.linalg.norm(engine.centre(box) - last))
            if distance <= engine.COLOUR_THRESHOLD and engine.HEIGHT_RATIO[0] <= ratio <= engine.HEIGHT_RATIO[1] and moved <= allowed:
                candidates.append((distance, box, keypoints))
        if not candidates:
            self.pending, self.streak = None, 0
            return self.view("re-finding", gap)
        candidates.sort(key=lambda c: c[0])
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < self.margin:
            self.pending, self.streak = None, 0
            return self.view("ambiguous", gap)
        distance, box, keypoints = candidates[0]
        same = self.pending is not None and extract.box_iou(self.pending[None], box[None])[0, 0] >= TRACK_IOU
        self.pending, self.streak = box, (self.streak + 1 if same else 1)
        if self.streak < engine.COLOUR_FRAMES:
            return self.view("re-finding", gap)
        self.refinds.append({"time": float(t), "gap_s": float(gap), "method": "colour", "colour_distance": float(distance)})
        self.box, self.keypoints, self.lost_since, self.pending, self.streak = box, keypoints, None, None, 0
        self.pose_missing_since = None
        return self.view("re-found", gap)


def pose_only_association(rows, start_s, end_s, hand, frame_height):
    """The fallback when the ball-to-hand chain fails. ``rows``: dicts with time, selection (an id or None), raw (the selected person's
    [17, 3] keypoints or None) and others ([(box, keypoints)] of the other people that frame). Returns (selection, release time, None)
    or (None, None, plain reason)."""
    window = [r for r in rows if start_s - 2.0 <= r["time"] <= end_s + 0.4]
    segments = sorted({r["selection"] for r in window if r["selection"] is not None and r["raw"] is not None})
    found, reasons = [], []
    for segment in segments:
        group = [r for r in window if r["selection"] == segment and r["raw"] is not None]
        at, why = pose_release_in_window([r["time"] for r in group], [r["raw"] for r in group], start_s, end_s, hand)
        if at is None:
            reasons.append(why)
            continue
        span = [r for r in rows if at - WINDOW_BEFORE_S - 0.05 <= r["time"] <= at + WINDOW_AFTER_S + 0.05]
        times = [r["time"] for r in span]
        if (not span or times[0] > at - WINDOW_BEFORE_S + 1e-6 or times[-1] < at + WINDOW_AFTER_S - 1e-6
                or any(r["selection"] != segment or r["raw"] is None for r in span) or max(np.diff(times), default=1.0) > MAX_GAP_S + 1e-6):
            reasons.append(plain_reason("no unbroken selection around the release"))
            continue
        if other_release_near(window, at, frame_height):
            reasons.append(plain_reason("another person released at the same time"))
            continue
        found.append((segment, at))
    if len(found) == 1:
        return found[0][0], found[0][1], None
    if len(found) > 1:
        return None, None, plain_reason("More than one selection matches this shot.")
    return None, None, reasons[0] if reasons else plain_reason("No selected person with usable release evidence.")


def other_release_near(rows, at, frame_height):
    """True if another plausible person (linked frame to frame by the pose app's StreamTracker) shows a ball-free release within
    ``OTHER_RELEASE_S`` of ``at``."""
    tracker, seen = engine.StreamTracker(), {}
    for r in rows:
        people = [(np.asarray(b, float), np.asarray(k, float)) for b, k in r.get("others", []) if plausible_person(b, k, frame_height)[0]]
        tracker.update(r["time"], np.array([p[0] for p in people]).reshape(-1, 4), np.array([p[1] for p in people]).reshape(-1, 17, 3))
        seen.update(tracker.tracks)                          # keep tracks that time out later: a person may release, then leave
    for track in seen.values():
        times, _, keypoints = track.arrays()
        if len(times) < 5:
            continue
        other, _ = pose_release_in_window(times, keypoints, at - OTHER_RELEASE_S, at + OTHER_RELEASE_S, None)
        if other is not None and abs(other - at) <= OTHER_RELEASE_S:
            return True
    return False


# ---------------------------------------------------------------- duplicate boxes around one person (dashboard selection)

SAME_POSE_JOINTS = 6            # two pose detections are one person if at least this many joints are confident in both ...
SAME_POSE_DISTANCE = 0.10       # ... and their median distance is at most this share of the box height
EXTENT_MARGIN = 0.15            # a duplicate player box lies inside the one skeleton's box grown by this share of its size
POSE_IOU = 0.3                  # a pose detection belongs to a box or group overlapping it this much


def iou(a, b):
    return float(extract.box_iou(np.asarray(a, float)[None], np.asarray(b, float)[None])[0, 0])


def same_pose(a, b):
    """True if two pose detections (box [4], keypoints [17, 3]) are the same skeleton: enough joints confident in both, close together."""
    ka, kb = np.asarray(a[1], float), np.asarray(b[1], float)
    both = (ka[:, 2] >= JOINT_LEVEL) & (kb[:, 2] >= JOINT_LEVEL)
    if int(both.sum()) < SAME_POSE_JOINTS:
        return False
    scale = max(engine.height(np.asarray(a[0], float)), engine.height(np.asarray(b[0], float)), 1.0)
    return float(np.median(np.linalg.norm(ka[both, :2] - kb[both, :2], axis=1))) <= SAME_POSE_DISTANCE * scale


def distinct_poses(poses, frame_height):
    """Plausible pose detections [(box, keypoints)], with repeated detections of one skeleton kept once (the more confident)."""
    kept = []
    for box, keypoints in sorted(((np.asarray(b, float), np.asarray(k, float)) for b, k in poses), key=lambda p: -float(np.mean(p[1][:, 2]))):
        if plausible_person(box, keypoints, frame_height)[0] and not any(same_pose((box, keypoints), other) for other in kept):
            kept.append((box, keypoints))
    return kept


def inside(box, extent, margin=EXTENT_MARGIN):
    """True if ``box`` lies inside ``extent`` grown by ``margin`` of its width and height on every side."""
    x1, y1, x2, y2 = extent
    dx, dy = margin * (x2 - x1), margin * (y2 - y1)
    return bool(box[0] >= x1 - dx and box[1] >= y1 - dy and box[2] <= x2 + dx and box[3] <= y2 + dy)


def pose_of(box, poses):
    """The keypoints of the one pose detection that clearly overlaps ``box``, or None (the dashboard's own matching rule)."""
    ranked = sorted(((iou(box, b), k) for b, k in poses), key=lambda m: -m[0])
    if not ranked or ranked[0][0] < POSE_IOU or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.15):
        return None
    return np.asarray(ranked[0][1], float)


def merge_duplicates(boxes, poses, frame_height, frame=None, signature=None):
    """Player boxes [N, 4] and pose detections [(box, keypoints)] -> (people, unclear, pose_only).

    ``people``: [{"box", "keypoints" (or None), "boxes": indices of the player boxes it stands for}]. Overlapping player boxes (IoU
    above ``PAIR_IOU``) form a group. The group becomes one person, with the skeleton's own box, only if the pose evidence says so:
    - exactly one distinct plausible skeleton accounts for the group: it overlaps the group, or contains all its boxes (the shooting
      detector's fragments of a person close to the camera);
    - every box of the group lies inside that skeleton's extent;
    - given a tracked ``signature`` and the ``frame``, the torso colour still matches it.
    Otherwise the boxes stay separate and the group is listed in ``unclear`` (two people, or not enough evidence), so the caller keeps
    refusing it. Nothing is merged without a skeleton.

    ``pose_only``: plausible skeletons that no player box accounts for (the shooting detector missed that person this frame), as
    [{"box", "keypoints", "boxes": []}]. The caller may use them only for a person it can verify by colour."""
    boxes = [np.asarray(b, float) for b in boxes]
    found = distinct_poses(poses, frame_height)
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if iou(boxes[i], boxes[j]) > PAIR_IOU:
                parent[root(j)] = root(i)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    people, unclear = [], []
    for members in sorted(groups.values()):
        if len(members) == 1:
            people.append({"box": boxes[members[0]], "keypoints": pose_of(boxes[members[0]], poses), "boxes": members})
            continue
        union = np.array([min(boxes[i][0] for i in members), min(boxes[i][1] for i in members),
                          max(boxes[i][2] for i in members), max(boxes[i][3] for i in members)])
        skeletons = [(b, k) for b, k in found if iou(b, union) >= POSE_IOU or any(iou(b, boxes[i]) >= POSE_IOU for i in members)
                     or all(inside(boxes[i], b) for i in members)]
        one = len(skeletons) == 1 and all(inside(boxes[i], skeletons[0][0]) for i in members)
        if one and signature is not None and frame is not None:
            colour = engine.torso_signature(frame, skeletons[0][1], union)
            one = colour is not None and engine.colour_distance(signature, colour) <= engine.COLOUR_THRESHOLD
        if one:
            people.append({"box": skeletons[0][0], "keypoints": skeletons[0][1], "boxes": members})
        else:
            unclear.append({"boxes": members, "skeletons": len(skeletons)})
            people += [{"box": boxes[i], "keypoints": pose_of(boxes[i], poses), "boxes": [i]} for i in members]
    pose_only = [{"box": b, "keypoints": k, "boxes": []} for b, k in found
                 if not any(iou(b, box) >= POSE_IOU or inside(box, b) for box in boxes)]
    return people, unclear, pose_only


# ---------------------------------------------------------------- rejection reasons in four plain categories (dashboard)

CATEGORIES = {
    "selection lost": "Select the shooter before they shoot, and keep them in view until the follow-through.",
    "not enough pose coverage": "Keep the shooter's whole upper body and hips in view from the load to the follow-through.",
    "release not found": "No clear shooting motion from the selected person: check the selected shooter and the shooting hand.",
    "not enough ball-to-hand evidence": "Keep one ball and the shooting hand in view, with the ball's path clear of other people.",
}
CATEGORY_OF = {
    "No selected person with usable release evidence.": "selection lost",
    "More than one selection matches this shot.": "selection lost",
    "Selection changed, pose disappeared, or frames were too sparse across the action.": "selection lost",
    "no unbroken selection around the release": "selection lost",
    "pose missing": "selection lost",
    "The full 1.0 s before / 0.3 s after release was not recorded.": "not enough pose coverage",
    "Too few confident upper-body and hip observations.": "not enough pose coverage",
    "Incomplete normalised pose window.": "not enough pose coverage",
    "too few pose frames": "not enough pose coverage",
    "torso not visible": "not enough pose coverage",
    "Shooting hand or torso is not clear at release.": "not enough pose coverage",
    "Shooting hand or torso disappeared during the release chain.": "not enough pose coverage",
    "shoulder or wrist not visible": "release not found",
    "wrist never above shoulder": "release not found",
    "elbow angle unavailable": "release not found",
    "no extended elbow before the wrist peak": "release not found",
    "Accepted flight anchor is absent or has competing ball detections.": "not enough ball-to-hand evidence",
    "Accepted flight observations are too far apart in time.": "not enough ball-to-hand evidence",
    "Competing ball detections make the release chain ambiguous.": "not enough ball-to-hand evidence",
    "Fewer than two distinct near-hand observations connect to the accepted flight.": "not enough ball-to-hand evidence",
    "Flight motion is implausibly discontinuous.": "not enough ball-to-hand evidence",
    "No observed release chain across the gap to the accepted flight.": "not enough ball-to-hand evidence",
    "Not enough accepted flight observations close to the estimated release.": "not enough ball-to-hand evidence",
    "The accepted ball track does not clearly separate from the shooting hand.": "not enough ball-to-hand evidence",
    "Tracked ball was not observed near the selected shooting hand.": "not enough ball-to-hand evidence",
}


def reason_category(raw):
    """(category, short hint) for a raw rejection reason: one of ``CATEGORIES``, or ("other", the plain reason) for an unknown text.
    Texts that ``plain_reason`` already turned into plain language are recognised too."""
    raw = raw or ""
    if raw.endswith("of window frames incomplete"):                     # live.shot_window
        raw = "Incomplete normalised pose window."
    plain = {plain_reason(key): key for key in CATEGORY_OF}
    category = CATEGORY_OF.get(raw) or CATEGORY_OF.get(plain.get(raw, ""))
    return (category, CATEGORIES[category]) if category else ("other", plain_reason(raw))
