"""Why real shots score lower than SPL: is it keypoint noise, position in the frame, or something else?

Only the own adaptation shots are used (never the reserved own test clips). Shots run in session order,
per player and recording. r is the relative distance: B2 distance / the references' median leave-one-out
distance; the score is computed from r. Compared:

- SPL clean shots of unseen players (leave-one-player-out) against the same r on own footage;
- reference choice: the first 10 shots (what enrolment does), 10 random shots, 10 evenly spaced shots, and
  per query the 10 nearest or farthest shots by spot in the frame (``live.shot_spot``). Any set drawn from
  the same shots as the query gives r near 1 by construction, so "nearest" and "random" near 1 prove little;
  "first 10" and "farthest" above 1 are the evidence, with joint deviation for the nearest spot;
- r binned by box height, keypoint confidence and spot distance, with Spearman correlations;
- causal checks: smoothing the keypoints, adding SPL noise matched to our jitter, the best release offset,
  turning the SPL query camera away from the references' camera, and joint variation against fault size.

Absolute B2 distances are reported but are no evidence on noise: the Mahalanobis distance divides by the
references' own covariance, so noise inflates both sides and largely cancels. Raw joint variation is the
measure in torso lengths.

Usage: python -m courtvision.pose.score_diagnosis
"""
import json
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from courtvision.pose import baselines, datasets, evaluate, faults, live, shot_detect, unlabelled
from courtvision.pose.extract import OUT as KEYPOINTS
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/score_diagnosis.json"
FIGURE = ROOT / "outputs/pose/figures/score_diagnosis.png"
SPLITS_OWN = ROOT / "data/pose/splits_own.json"
ENROLLED = live.ENROLMENT_SHOTS
MIN_SHOTS = 12                               # a player in a recording needs later shots to score
RANDOM_DRAWS = 40
YAWS = (0, 5, 10, 20, 30, 45)                # degrees between the references' camera and the query camera
OFFSETS = range(-3, 4)                       # frames around the detected release
BINS = {"box_height": (0, 550, 800, 5000), "confidence": (0, 0.93, 0.97, 1.01),
        "spot_distance": (0, 0.05, 0.10, 0.20, 9)}
JOINT_GROUPS = {"shoulders": [5, 6], "shooting arm": [8, 10], "guide arm": [7, 9], "hips": [11, 12], "legs": [13, 14, 15, 16]}
SEED = 0


# ---------------------------------------------------------------- own shots

def frame_size(video_path):
    capture = cv2.VideoCapture(str(ROOT / video_path))
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return size


def shot_rows(sequences, metadata, keypoints_dir, seconds, video_paths, source):
    """One row per shot: session time, spot, box height and keypoint confidence."""
    sizes, rows = {}, []
    for i, shot in enumerate(metadata.itertuples()):
        data = np.load(keypoints_dir / f"{shot.shot_uid}.npz")
        index = int(np.argmin(np.abs(data["frame_indices"] - shot.release_frame)))
        path = video_paths[shot.video_id]
        size = sizes.setdefault(path, frame_size(path))
        box = data["boxes"][index]
        spot = live.shot_spot(data["keypoints"][index], box, size)
        rows.append({"shot_uid": shot.shot_uid, "recording": shot.recording_id[-2:], "player": shot.player_id, "row": i,
                     "source": source, "seconds": seconds[shot.shot_uid]["seconds"], "box_height": float(box[3] - box[1]),
                     "confidence": float(sequences[i, :, 5:, 2].mean()), "spot_x": spot[0], "spot_y": spot[1]})
    return pd.DataFrame(rows)


def own_shots(mined=False):
    """(sequences, table) of the own adaptation shots in session order; ``mined`` adds the mined shots, whose
    player comes from torso hue and is unconfirmed. The reserved own test clips are never loaded."""
    splits = json.loads(SPLITS_OWN.read_text(encoding="utf-8"))
    index = shot_detect.load_shot_index()
    paths = index.drop_duplicates("video_id").set_index("video_id").video_path.to_dict()
    seconds = splits["adaptation"]["source_time"]
    sequences, metadata = datasets.load("own_2d")
    allowed = metadata.shot_uid.isin(splits["adaptation"]["labelled"]).to_numpy()
    sequences, metadata = sequences[allowed], metadata[allowed].reset_index(drop=True)
    table = shot_rows(sequences, metadata, KEYPOINTS, seconds, paths, "labelled")
    if mined:
        extra, extra_meta = datasets.load("own_unlabelled_2d")
        allowed = extra_meta.shot_uid.isin(splits["adaptation"]["mined"]).to_numpy()
        extra, extra_meta = extra[allowed], extra_meta[allowed].reset_index(drop=True)
        paths.update({video: f"videos/{video}" for video in extra_meta.video_id.unique()})
        rows = shot_rows(extra, extra_meta, unlabelled.KEYPOINTS_DIR, seconds, paths, "mined")
        rows["row"] += len(sequences)
        table, sequences = pd.concat([table, rows], ignore_index=True), np.concatenate([sequences, extra])
    return sequences, table.sort_values(["recording", "player", "seconds"]).reset_index(drop=True)


def players(table):
    """{(recording, player): that group's rows in session order} with enough labelled shots."""
    return {key: group.reset_index(drop=True) for key, group in table.groupby(["recording", "player"])
            if (group.source == "labelled").sum() >= MIN_SHOTS}


def group_name(key):
    return f"{key[0]} {key[1]}"


# ---------------------------------------------------------------- measures

def relative(b2, references, queries):
    """r of each query against these references."""
    return b2.score(queries, references) / np.median(live.leave_one_out_distances(b2, references))


def smooth(sequences, window=7):
    out = np.array(sequences, float)
    out[..., :2] = savgol_filter(out[..., :2], window, 2, axis=1)
    return out


def jitter(sequences):
    """RMS second difference over time of the body joints, in torso lengths per grid step squared."""
    return float(np.sqrt(np.nanmean(np.diff(sequences[..., 5:, :2], n=2, axis=1) ** 2)))


def joint_deviation(queries, references):
    """Median distance of each joint group to the references' mean shot, in torso lengths."""
    errors = np.linalg.norm(queries[..., :2] - references[..., :2].mean(axis=0), axis=-1)
    return {name: float(np.median(errors[:, :, joints])) for name, joints in JOINT_GROUPS.items()}


def spot_distances(group, references, queries, neighbour):
    spots = group[["spot_x", "spot_y"]].to_numpy()
    return np.array([live.spot_distance(spots[q], spots[references], neighbour) for q in queries])


def reference_choice(b2, x, group, rng):
    """Median r by which shots are the references."""
    n, spots = len(x), group[["spot_x", "spot_y"]].to_numpy()
    random_r = []
    for _ in range(RANDOM_DRAWS):
        order = rng.permutation(n)
        random_r.append(float(np.median(relative(b2, x[order[:ENROLLED]], x[order[ENROLLED:]]))))
    spaced = np.linspace(0, n - 1, ENROLLED).round().astype(int)
    others = np.setdiff1d(np.arange(n), spaced)
    nearest, farthest = [], []
    for i in range(n):
        rest = np.delete(np.arange(n), i)
        order = rest[np.argsort(np.linalg.norm(spots[rest] - spots[i], axis=1))]
        nearest.append(relative(b2, x[order[:ENROLLED]], x[i:i + 1])[0])
        farthest.append(relative(b2, x[order[-ENROLLED:]], x[i:i + 1])[0])
    return {"first 10": float(np.median(relative(b2, x[:ENROLLED], x[ENROLLED:]))), "10 random": float(np.median(random_r)),
            "10 evenly spaced": float(np.median(relative(b2, x[spaced], x[others]))),
            "10 nearest spot": float(np.median(nearest)), "10 farthest spot": float(np.median(farthest))}


def covariates(b2, x, group):
    """Later shots against the first 10: one row per shot with r and what might explain it."""
    later = np.arange(ENROLLED, len(x))
    rows = group.iloc[later].copy()
    rows["r"] = relative(b2, x[:ENROLLED], x[ENROLLED:])
    references = np.arange(ENROLLED)
    for neighbour in (1, live.SPOT_NEIGHBOUR, ENROLLED // 2):
        rows[f"spot_{neighbour}"] = spot_distances(group, references, later, neighbour)
    rows["spot_distance"] = rows[f"spot_{live.SPOT_NEIGHBOUR}"]
    return rows


def correlations(rows):
    columns = ["box_height", "confidence", "seconds", "spot_1", f"spot_{live.SPOT_NEIGHBOUR}", f"spot_{ENROLLED // 2}"]
    return {column: float(spearmanr(rows.r, rows[column])[0]) for column in columns}


def binned(rows):
    out = {}
    for column, edges in BINS.items():
        labels = pd.cut(rows[column], edges, right=False)
        out[column] = [{"from": float(interval.left), "to": float(interval.right), "shots": int(len(part)),
                        "median_r": float(part.r.median())} for interval, part in rows.groupby(labels, observed=True)]
    return out


def release_offset(b2, x, group):
    """Median r when each later shot takes its best release within ``OFFSETS`` frames (a lower bound)."""
    index = shot_detect.load_shot_index().set_index("shot_uid")
    references, stats = x[:ENROLLED], np.median(live.leave_one_out_distances(b2, x[:ENROLLED]))
    best = []
    for uid in group.shot_uid.iloc[ENROLLED:]:
        shot = index.loc[uid].copy()
        shot["shot_uid"] = uid
        windows = [datasets.own_sequence(shot, offset=offset)[0] for offset in OFFSETS]
        windows = np.array([w for w in windows if w is not None])
        best.append(b2.score(windows, references).min() / stats)
    return float(np.median(best))


def behind_camera_shots(player, spl, yaw=0.0):
    """(references, queries) of an SPL player from a camera behind them, as in our footage; ``yaw`` turns only
    the queries' camera."""
    sequences, metadata = spl
    camera = replace(evaluate.fixed_camera(player), yaw=0.0, pitch=5.0, distance=9.0)
    mine = metadata[metadata.participant == player]
    order = mine.index.to_numpy()[evaluate.reference_order(len(mine), player, evaluate.SEED)]

    def shots(chosen, cam):
        return np.array([evaluate.view(sequences[i], metadata.loc[i], cam) for i in chosen])

    return shots(order[:ENROLLED], camera), shots(order[ENROLLED:], replace(camera, yaw=float(yaw)))


def spl_checks(own_jitter):
    """Per unseen SPL player: r of clean shots, the same with noise matched to our jitter, the yaw curve and
    the joint variation, with the camera behind the shooter as in our footage."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = evaluate.load_spl()
    rng = np.random.default_rng(SEED)
    rows, deviation, yaw_curve, spl_jitter = [], [], {yaw: [] for yaw in YAWS}, []
    for fold in splits["folds"]:
        player = fold["test"][0]
        views, meta = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        b2 = baselines.PCAMahalanobis(live.FINAL_COMPONENTS).fit(views, meta)
        protocol = evaluate.cached_protocol(player, "fixed", spl, evaluate.SEED)
        clean = protocol.queries[(protocol.info.fault == "clean").to_numpy()]
        references = protocol.references[:ENROLLED]
        distances = live.leave_one_out_distances(b2, references)
        spl_jitter.append(jitter(clean))
        extra = np.sqrt(max(own_jitter ** 2 - jitter(clean) ** 2, 0) / 6)      # a second difference has variance 6 sd^2

        def noisy(windows):
            out = np.array(windows, float)
            out[..., :2] += rng.normal(0, extra, out[..., :2].shape)
            return out

        rows.append({"player": player, "typical_distance": float(np.median(distances)),
                     "clean_distance": float(np.median(b2.score(clean, references))),
                     "r": float(np.median(relative(b2, references, clean))),
                     "r_matched_noise": float(np.median(relative(b2, noisy(references), noisy(clean))))})
        for yaw in YAWS:
            behind, turned = behind_camera_shots(player, spl, yaw)
            yaw_curve[yaw].append(float(np.median(relative(b2, behind, turned))))
            if yaw == 0:
                deviation.append(joint_deviation(turned, behind))
    table = pd.DataFrame(rows)
    return {"players": rows, "r": float(table.r.median()), "r_matched_noise": float(table.r_matched_noise.median()),
            "yaw_curve": {str(yaw): float(np.mean(values)) for yaw, values in yaw_curve.items()},
            "joint_deviation_behind_camera": pd.DataFrame(deviation).mean().to_dict(), "jitter": float(np.mean(spl_jitter))}


def fault_size(sequences):
    """Largest movement of the shooting wrist caused by a medium fault, median over shots, torso lengths."""
    def peak(function, magnitude):
        return float(np.median([np.linalg.norm(function(s, magnitude)[0][:, 10, :2] - s[:, 10, :2], axis=1).max()
                                for s in sequences]))
    return {"elbow flare 15 deg": peak(faults.elbow_flare_2d, 15), "short follow-through 0.6": peak(faults.short_follow_through_2d, 0.6)}


# ---------------------------------------------------------------- report

def plot(results, path=FIGURE):
    """Left: r by reference choice per player. Right: the SPL yaw curve on the same scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, line, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    series = {"first 10": "#2a78d6", "10 evenly spaced": "#eb6834", "10 farthest spot": "#1baf7a"}
    groups = results["own"]
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]},
                                facecolor=surface)
    for axis in axes:
        axis.set_facecolor(surface)
        axis.grid(axis="y", color=line, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0, labelsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(line)
    left, right = axes
    spl = results["spl"]["r"]
    for axis in axes:
        axis.axhline(spl, color=muted, linewidth=1)
    names = list(groups)
    for offset, (choice, colour) in zip((-0.16, 0, 0.16), series.items()):
        values = [groups[n]["reference_choice"][choice] for n in names]
        left.scatter(np.arange(len(names)) + offset, values, s=70, color=colour, edgecolors=surface, linewidths=1.5, zorder=3,
                     label=choice)
        if choice == "first 10":
            for i, value in enumerate(values):
                left.annotate(f"{value:.2f}", (i + offset, value), xytext=(-7, 0), textcoords="offset points", ha="right",
                              va="center", color=ink, fontsize=9)
    left.set_xticks(range(len(names)), [f"{n} ({groups[n]['shots']} shots)" for n in names], color=ink)
    left.set_xlim(-0.5, len(names) - 0.5)
    left.set_ylabel("relative distance r", color=muted, fontsize=10)
    left.set_title("Real shots: r depends on which shots are the references", loc="left", color=ink, fontsize=11)
    left.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=muted, handletextpad=0.2)
    left.annotate(f"SPL clean, unseen players: {spl:.2f}", (-0.5, spl), xytext=(2, -12), textcoords="offset points",
                  ha="left", color=muted, fontsize=8.5)
    yaws = [int(y) for y in results["spl"]["yaw_curve"]]
    values = list(results["spl"]["yaw_curve"].values())
    right.plot(yaws, values, color=series["first 10"], linewidth=2, marker="o", markersize=7,
               markeredgecolor=surface, markeredgewidth=1.5, zorder=3)
    for yaw, value in zip(yaws, values):
        if yaw in (20, 45):
            right.annotate(f"{value:.2f}", (yaw, value), xytext=(-4, 8), textcoords="offset points", ha="right", color=ink, fontsize=9)
    right.set_xticks(yaws)
    right.set_xlabel("degrees between reference and shot cameras", color=muted, fontsize=10)
    right.set_title("SPL clean shots: turning the view alone raises r", loc="left", color=ink, fontsize=11)
    right.tick_params(labelleft=True)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=surface)
    plt.close(figure)


def diagnose(write=True, log=print):
    b2 = live.final_b2()
    sequences, table = own_shots()
    groups = players(table)
    skipped = {group_name(key): int(len(group)) for key, group in table.groupby(["recording", "player"])
               if (key[0], key[1]) not in groups}
    rng = np.random.default_rng(SEED)
    own, pooled = {}, []
    all_own = sequences[table.row.to_numpy()]
    spl = spl_checks(jitter(all_own))
    log(f"SPL: r {spl['r']:.2f}, with matched noise {spl['r_matched_noise']:.2f}, yaw {spl['yaw_curve']}")
    for key, group in groups.items():
        x = sequences[group.row.to_numpy()]
        rows = covariates(b2, x, group)
        pooled.append(rows)
        references = x[:ENROLLED]
        distances = live.leave_one_out_distances(b2, references)
        nearest = []
        spots = group[["spot_x", "spot_y"]].to_numpy()
        for i in range(len(x)):
            rest = np.delete(np.arange(len(x)), i)
            nearest.append(joint_deviation(x[i:i + 1], x[rest[np.argsort(np.linalg.norm(spots[rest] - spots[i], axis=1))[:ENROLLED]]]))
        own[group_name(key)] = {
            "shots": int(len(group)), "later_shots": int(len(rows)),
            "typical_distance_first_10": float(np.median(distances)), "spread_first_10": live.profile_normalisation(distances)["mad"],
            "later_distance": float(np.median(b2.score(x[ENROLLED:], references))),
            "reference_choice": reference_choice(b2, x, group, rng), "spearman_with_r": correlations(rows),
            "bins": binned(rows), "r_smoothed": float(np.median(relative(b2, smooth(references), smooth(x[ENROLLED:])))),
            "r_best_release_offset": release_offset(b2, x, group),
            "joint_deviation_first_10": joint_deviation(x[ENROLLED:], references),
            "joint_deviation_nearest_spot": pd.DataFrame(nearest).median().to_dict(),
            "frame_position": {"hip_x_range": [float(group.spot_x.min()), float(group.spot_x.max())],
                               "box_height_range_px": [float(group.box_height.min()), float(group.box_height.max())]}}
        log(f"{group_name(key)}: {own[group_name(key)]['reference_choice']}")
    rows = pd.concat(pooled, ignore_index=True)
    result = {"shots": "own adaptation shots, labelled; first 10 in session order are the references",
              "skipped_too_few_shots": skipped, "note": "absolute B2 distances are no evidence on noise: the Mahalanobis "
              "distance divides by the references' own covariance. Raw joint deviations are in torso lengths.",
              "spl": spl, "own": own, "pooled_later_shots": {"spearman_with_r": correlations(rows), "bins": binned(rows)},
              "own_jitter": jitter(all_own), "fault_size_torso_lengths": fault_size(all_own)}
    if write:
        RESULTS_JSON.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        plot(result)
    return result


if __name__ == "__main__":
    diagnose()
