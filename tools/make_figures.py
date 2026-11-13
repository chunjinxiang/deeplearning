"""Explanatory charts and figures for the pose notebooks, saved as PNGs in docs/figures/.

Saved results only, except where noted. Nothing here runs on the 6 Nov session or the online videos, and no frame of an online
video is read. Development computations (allowed for these figures only, never a test result):
- ``scores``: frozen B2, A and V1 upper on the old own adaptation shots (01 navy, 01 red, 02 red), stored Accurate keypoints, each group
  enrolled on its first 10 usable windows, later shots scored clean and with the final tests' 2D arm faults (``final_tests.faulted``).
  Cached in outputs/pose/figures_cache/ (git-ignored); used by the histograms and the failure gallery.
- ``tsne``: frozen MotionBERT block 1 pooled features of SPL protocol windows (fixed camera), clean and with a 20 degree elbow flare.
- ``deviation``: the app's card for one SPL shot with a 20 degree elbow flare, frozen V1 upper enrolled on that player's 10 protocol
  references. The frozen fits saw all 5 SPL players, so this shows how the card works, not a test.

Every figure's sources (file and key) and computed counts go in docs/figures/figures.json.

Usage, from the project root: python tools/make_figures.py [development scores tsne deviation views gallery speed]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from courtvision.pose import preprocess  # noqa: E402
from courtvision.pose.extract import EDGES  # noqa: E402

OUT = ROOT / "docs/figures"
CACHE = ROOT / "outputs/pose/figures_cache"
INFO_JSON = OUT / "figures.json"
DATA = ROOT / "data/pose"

# The dataviz skill's reference palette (validated: adjacent CVD and normal-vision checks pass; aqua and yellow are under 3:1 on the
# surface, so every series that uses them is labelled directly).
SURFACE, INK, MUTED, GRID, FAINT = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c9c8c3"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SCORER_COLOURS = {"B2": BLUE, "A": ORANGE, "block 1": AQUA, "V1 upper": YELLOW}
LEFT_SIDE, RIGHT_SIDE = BLUE, ORANGE
DIVERGING = LinearSegmentedColormap.from_list("cool-grey-warm", [BLUE, "#e4e3df", ORANGE])
RELEASE_ROW = int(np.argmin(np.abs(preprocess.GRID48)))
STRIP_TIMES = {"load": -0.6, "release": 0.0, "follow-through": 0.25}     # the app's preview moments
SEED = 0


def style():
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9,
                         "axes.edgecolor": FAINT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False, "legend.frameon": False, "legend.labelcolor": MUTED})


def grid_lines(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name, info):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: {path.stat().st_size / 1e3:.0f} kB", flush=True)
    return {"file": f"docs/figures/{name}.png", **info}


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def draw_skeleton(ax, pose, colour=None, alpha=1.0, lw=1.6, seen=None):
    """One normalised 2D pose [17, >=2] (y up); blue = left side, orange = right side unless one colour is given."""
    seen = np.ones(len(pose), bool) if seen is None else seen
    for a, b in EDGES:
        if seen[a] and seen[b]:
            ax.plot(pose[[a, b], 0], pose[[a, b], 1], color=colour or (LEFT_SIDE if a % 2 else RIGHT_SIDE), lw=lw, alpha=alpha,
                    solid_capstyle="round")


def tidy(ax):
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]), ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------- 1. development story

STORY = [   # (label, SPL random-camera source, own-footage source, status)
    ("B2", ("summary", ["B2-PCA-Mahalanobis"]), ("upper_body.json", "own/variants/a/overall/baseline_auc"), "option"),
    ("v1 CNN", ("summary", [f"v1-tcnn-lid0-seed{s}" for s in range(3)]), None, "ablation"),
    ("masked CNN", ("summary", [f"e3-mask-nce0-maha-seed{s}" for s in range(3)]), None, "ablation"),
    ("v2 transformer", ("summary", [f"v2-stt-nce0-maha-seed{s}" for s in range(3)]), None, "ablation"),
    ("comparator", ("held_out", "comparator-base-seed0"), None, "ablation"),
    ("3D lifter", ("held_out", "B2-lifted"), None, "ablation"),
    ("MotionBERT frozen", ("summary", ["mb-frozen-pooled-seed0"]), ("motionbert_generalisation.json", "own_footage/mb-frozen:pooled/best/mean_auc"), "ablation"),
    ("MotionBERT fine-tuned", ("best_of", ["mb-masked-pooled-seed0", "mb-lift-camera-3d-b2-seed0", "mb-lift-canonical-3d-b2-seed0"]), None, "ablation"),
    ("block 1", ("summary", ["mb-frozen-block1-pooled-seed0"]), ("combined_models.json", "own_footage/mb-frozen-block1:pooled/best/mean_auc"), "ablation"),
    ("A (upper body)", ("summary", ["upper-b2"]), ("upper_body.json", "own/variants/a/overall/auc"), "option"),
    ("V1 upper", ("summary", ["v1-legs-masked-fixed-upper"]), ("deep_last.json", "own/v1-upper/overall/auc"), "default"),
    ("V1 upper + A (fusion)", ("summary", ["deep-fusion-0.5"]), ("deep_last.json", "own/fusion/overall/auc"), "option"),
    ("V3-early", ("summary", ["v3-early-b1-upper"]), "trained on own footage", "ablation"),
    ("V3-aug", ("summary", ["v3-aug-2p"]), "trained on own footage", "ablation"),
]
STATUS_COLOURS = {"default": BLUE, "option": ORANGE, "ablation": FAINT}


def dig(data, key):
    for part in key.split("/"):
        data = data[part]
    return float(data)


def make_development():
    summary = pd.read_csv(DATA / "results_summary.csv")
    summary = summary[(summary.k == 10) & (summary.condition == "random")].drop_duplicates("model", keep="last").set_index("model").mean_auc
    held = pd.read_csv(DATA / "results_lofo.csv")
    held = held[held.condition == "random"].groupby("model").auc.mean()
    rows = []
    for label, (kind, names), own, status in STORY:
        if kind == "summary":
            spl, note, source = float(np.mean([summary[n] for n in names])), "", f"results_summary.csv random k=10: {', '.join(names)}"
        elif kind == "best_of":
            best = max(names, key=lambda n: summary[n])
            spl, note, source = float(summary[best]), f"best of 3 ({best.split('-seed')[0]})", f"results_summary.csv random k=10: best of {', '.join(names)}"
        else:
            spl, note, source = float(held[names]), f"held-out faults (B2 {held['B2-PCA-Mahalanobis']:.3f})", f"results_lofo.csv random: {names}"
        if label == "V3-aug":
            note = "2 SPL players"
        own_value, own_source = None, own if isinstance(own, str) else "not measured"
        if isinstance(own, tuple) and own[1]:
            own_value, own_source = dig(load_json(own[0]), own[1]), f"{own[0]}: {own[1]}"
        rows.append({"model": label, "status": status, "spl_random_auc": round(spl, 4), "spl_note": note, "spl_source": source,
                     "own_auc": None if own_value is None else round(own_value, 4), "own_source": own_source})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, gridspec_kw={"wspace": 0.06})
    y = np.arange(len(rows))[::-1]
    for ax, key, title, low in ((left, "spl_random_auc", "SPL, random camera per shot: fault AUC", 0.45),
                                (right, "own_auc", "Old own footage, synthetic arm faults: fault AUC", 0.45)):
        for yi, row in zip(y, rows):
            value = row[key]
            if value is None:
                ax.text(low + 0.005, yi, row["own_source"], va="center", fontsize=8, color=MUTED, style="italic")
                continue
            hatch = "////" if "held-out" in row["spl_note"] and key == "spl_random_auc" else None
            ax.barh(yi, value - low, left=low, height=0.62, color=STATUS_COLOURS[row["status"]], edgecolor=SURFACE if not hatch else MUTED,
                    hatch=hatch, linewidth=0.6)
            text = f"{value:.3f}" + (f"  {row['spl_note']}" if key == "spl_random_auc" and row["spl_note"] else "")
            ax.text(value + 0.004, yi, text, va="center", fontsize=8, color=INK)
        ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(low, 1.0)
        ax.set_title(title)
        grid_lines(ax, "x")
    left.text(0.502, len(rows) - 0.35, "chance", fontsize=7.5, color=MUTED)
    left.set_yticks(y, [f"{r['model']}  [{r['status']}]" for r in rows])
    left.tick_params(axis="y", length=0, labelcolor=INK)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=STATUS_COLOURS[s], label=s) for s in ("default", "option", "ablation")] + \
              [Patch(facecolor=FAINT, edgecolor=MUTED, hatch="////", label="different test: held-out fault types")]
    fig.legend(handles=handles, loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("How the scorer was developed: models in the order built, top to bottom (10 references per player)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    return save(fig, "development_story", {"rows": rows, "note": "own-footage AUCs come from each section's own test of the adaptation shots; "
                                           "the protocols are close but were run at different times"})


# ---------------------------------------------------------------- development scores (items 2a and 7)

DEV_SCORERS = ("B2", "A", "V1 upper")
FINGERPRINT_NOTES = {}


def load_frozen(names):
    """``frozen.load``'s checks (fit hash, SPL fingerprint, mapping hash), with one difference: a mapping passes if its bytes match the frozen
    hash with either line ending. Git's autocrlf rewrites the working copies with CRLF on Windows, which changes the raw-byte hash and nothing
    else (the committed files match their frozen hashes)."""
    import hashlib
    from courtvision.pose import evaluate, frozen
    from courtvision.pose.shot_index import digest
    record = json.loads(frozen.FROZEN_JSON.read_text(encoding="utf-8"))
    spl, out = evaluate.load_spl(), {}
    for name in names:
        row, path = record["scorers"][name], frozen.FOLDER / f"{frozen.slug(name)}.pkl"
        if digest(path) != row["fit_sha256"]:
            raise ValueError(f"{name}: the saved fit isn't the frozen one")
        out[name] = pickle.loads(path.read_bytes())
        if frozen.fingerprint(out[name], spl) != row["fingerprint"]:
            # The fit file is the frozen one (hash above), but its SPL distances no longer round to the frozen fingerprint in this
            # environment (numpy was changed by the export task's nncf install; other numpy versions don't restore it either). These
            # figures are development illustrations, so the fit is used and the mismatch is recorded, not hidden.
            FINGERPRINT_NOTES[name] = "fit hash matches; SPL fingerprint does not reproduce in this environment"
            print(f"warning: {name}: {FINGERPRINT_NOTES[name]}", flush=True)
        mapping = row["mapping"]
        if mapping:
            raw = (ROOT / mapping["file"]).read_bytes()
            if mapping["sha256"] not in {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}:
                raise ValueError(f"{name}: its mapping changed after the freeze")
    return out


def dev_scores():
    """Per-shot 0-100 scores on old own adaptation shots, clean and faulted, for B2, A and V1 upper (cached)."""
    cache = CACHE / "dev_scores.pkl"
    if cache.is_file():
        return pickle.loads(cache.read_bytes())
    from app.pose import distill_eval
    from courtvision.pose import datasets, final_tests, frozen, live, score_diagnosis
    _, table = score_diagnosis.own_shots()
    index = distill_eval.adaptation_index().set_index("shot_uid", drop=False)
    groups = {score_diagnosis.group_name(key): index.loc[group.shot_uid] for key, group in score_diagnosis.players(table).items()}
    windows = {name: distill_eval.usable_windows(group, datasets.KEYPOINTS) for name, group in groups.items()}
    fitted = load_frozen(list(DEV_SCORERS))
    legs, identity = live.final_part("lower"), live.final_b2()
    rows = []
    for name in DEV_SCORERS:
        model, mapping = final_tests.distance_model(name, fitted[name]), final_tests.mapping_of(name)
        for group, shots in windows.items():
            uids = list(shots)
            references = np.array([shots[u] for u in uids[:live.ENROLMENT_SHOTS]])
            profile = live.FormScorer(references, model, legs=legs, identity=identity, calibration=mapping)
            later = uids[live.ENROLMENT_SHOTS:]
            variants = {("clean", 0): np.array([shots[u] for u in later]), **final_tests.faulted([shots[u] for u in later], knee=False)}
            for (kind, size), batch in variants.items():
                for uid, window in zip(later, batch):
                    card = profile.score(window)
                    rows.append({"scorer": name, "group": group, "shot_uid": uid, "fault": kind, "size": size, "score": float(card["score"]),
                                 "top": card["top"], "window": window if name == "V1 upper" else None})
        print(f"scored {name}", flush=True)
    out = {"rows": rows, "references": {g: np.array([s[u] for u in list(s)[:live.ENROLMENT_SHOTS]]) for g, s in windows.items()},
           "counts": {g: {"usable": len(s), "later": max(0, len(s) - live.ENROLMENT_SHOTS)} for g, s in windows.items()}}
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def make_scores():
    data = dev_scores()
    frame = pd.DataFrame([{k: v for k, v in r.items() if k not in ("window", "top")} for r in data["rows"]])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    bins = np.linspace(0, 100, 26)
    for ax, name in zip(axes, DEV_SCORERS):
        mine = frame[frame.scorer == name]
        clean, faulty = mine[mine.fault == "clean"].score, mine[mine.fault != "clean"].score
        ax.hist(clean, bins=bins, density=True, color=BLUE, alpha=0.55, label=f"clean ({len(clean)})")
        ax.hist(faulty, bins=bins, density=True, color=ORANGE, alpha=0.55, label=f"arm fault ({len(faulty)})")
        ax.axvline(clean.median(), color=BLUE, lw=1.4)
        ax.axvline(faulty.median(), color=ORANGE, lw=1.4, ls=(0, (4, 2)))
        ax.set_title(f"{name}: medians {clean.median():.0f} clean, {faulty.median():.0f} faulty")
        ax.set_xlabel("0-100 consistency score")
        ax.legend(loc="upper left", fontsize=8)
        grid_lines(ax)
    axes[0].set_ylabel("share of shots (density)")
    fig.suptitle("DEVELOPMENT DATA, not the final tests: old own adaptation shots, each group enrolled on its first 10, later shots clean "
                 "or with an arm fault", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    hist = save(fig, "dev_score_histograms", {"data": "old own adaptation shots, stored Accurate keypoints; frozen fits and mappings; "
                                              "arm faults as final_tests.ARM (elbow flare 15 and 20 deg, short follow-through 0.6 and 0.8)",
                                              "counts": data["counts"],
                                              "medians": {n: {"clean": float(frame[(frame.scorer == n) & (frame.fault == 'clean')].score.median()),
                                                              "faulty": float(frame[(frame.scorer == n) & (frame.fault != 'clean')].score.median())}
                                                          for n in DEV_SCORERS}})
    tests = load_json("final_tests.json")
    columns = [("online", tests["online"]["scorers"]), ("session, phone A", tests["angle"]["phones"]["A"]),
               ("session, phone B", tests["angle"]["phones"]["B"])]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9))
    saved = {}
    for ax, key, label, line in ((axes[0], "arm_auc", "arm-fault AUC", 0.5), (axes[1], "median_score", "median score of clean later shots", None)):
        x, ticks, spans = 0, [], []
        for column, scorers in columns:
            shooters = list(scorers["B2"]["per_shooter"])
            start = x
            for shooter in shooters:
                for k, name in enumerate(DEV_SCORERS):
                    value = scorers[name]["per_shooter"][shooter][key]
                    saved.setdefault(column, {}).setdefault(shooter, {}).setdefault(name, {})[key] = value
                    ax.scatter(x + (k - 1) * 0.24, value, s=34, color=SCORER_COLOURS[name], edgecolor=SURFACE, linewidth=1, zorder=3,
                               label=name if (column, shooter) == (columns[0][0], shooters[0]) else None)
                ticks.append((x, shooter))
                x += 1.3 if column == "online" else 1
            spans.append((column, (start + x - (1.3 if column == "online" else 1)) / 2))
            x += 0.8
        if line is not None:
            ax.axhline(line, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.text(ticks[-1][0] + 0.4, line + 0.005, "chance", fontsize=7.5, color=MUTED, ha="right", va="bottom")
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7.5)
        for column, centre in spans:
            ax.annotate(column, (centre, 0), xycoords=("data", "axes fraction"), xytext=(0, -24), textcoords="offset points",
                        ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_title(f"Final tests as saved: {label}, per shooter")
        grid_lines(ax)
    axes[0].legend(loc="upper right", fontsize=8, ncols=3)
    fig.tight_layout()
    summary = save(fig, "test_summaries", {"source": "data/pose/final_tests.json: online/scorers and angle/phones/{A,B}, per_shooter arm_auc "
                                           "and median_score (scores of clean later shots)", "values": saved})
    return {"histograms": hist, "summaries": summary}


# ---------------------------------------------------------------- 3. t-SNE of block 1 features

def make_tsne():
    from sklearn.manifold import TSNE
    from courtvision.pose import frozen
    block = load_frozen(["block 1"])["block 1"]
    windows, players, flared = [], [], []
    for path in sorted((ROOT / "outputs/pose/protocol").glob("P000?_fixed_seed0.npz")):
        data = np.load(path)
        keep = (data["info_fault"] == "clean") | ((data["info_fault"] == "elbow_flare") & (data["info_magnitude"] == 20))
        windows.append(data["queries"][keep])
        players += [path.name[:5]] * int(keep.sum())
        flared += list(data["info_fault"][keep] == "elbow_flare")
    windows, players, flared = np.concatenate(windows), np.array(players), np.array(flared)
    features = np.asarray(block.features(windows), float)
    features = (features - features.mean(0)) / (features.std(0) + 1e-9)
    points = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(features)
    names = sorted(set(players))
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.0))
    for ax, name in zip(axes, names):
        ax.scatter(points[:, 0], points[:, 1], s=6, color=GRID, linewidth=0)
        mine = players == name
        ax.scatter(*points[mine & ~flared].T, s=14, color=BLUE, linewidth=0, label="clean")
        ax.scatter(*points[mine & flared].T, s=16, facecolor="none", edgecolor=ORANGE, linewidth=0.9, label="20 deg elbow flare")
        ax.set_title(f"{name} highlighted")
        tidy(ax)
    axes[0].legend(loc="lower left", fontsize=7.5, handletextpad=0.2)
    fig.suptitle("Frozen MotionBERT block 1 features of SPL shots (one fixed camera per player), t-SNE: each panel highlights one player",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    return save(fig, "block1_tsne", {"data": "outputs/pose/protocol/P000?_fixed_seed0.npz: clean and elbow_flare 20 queries",
                                     "windows": int(len(windows)), "per_player": {n: int((players == n).sum()) for n in names},
                                     "method": f"block 1 pooled features (frozen fit's backbone), standardised, t-SNE perplexity 30, seed {SEED}"})


# ---------------------------------------------------------------- 4. deviation heatmap

def make_deviation(player="P0002"):
    from courtvision.pose import final_tests, frozen, live
    data = np.load(ROOT / "outputs/pose/protocol" / f"{player}_fixed_seed0.npz")
    flare = np.flatnonzero((data["info_fault"] == "elbow_flare") & (data["info_magnitude"] == 20))[0]
    query, trial = data["queries"][flare].astype(float), str(data["info_trial_id"][flare])
    model = final_tests.distance_model("V1 upper", load_frozen(["V1 upper"])["V1 upper"])
    profile = live.FormScorer(data["references"].astype(float), model, legs=live.final_part("lower"), identity=live.final_b2(),
                              calibration=final_tests.mapping_of("V1 upper"))
    card = profile.score(query)
    cells = profile.cells(profile.knn.deviation_map(query[None], profile.references)[0])
    mean, spread = np.nanmean(profile.loo_cells, axis=0), np.nanstd(profile.loo_cells, axis=0)
    z = (cells - mean) / np.maximum(spread, 0.05 * np.abs(mean) + 1e-6)          # as live.FormScorer.score
    fig, (heat, body) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    limit = float(np.nanmax(np.abs(z)))
    image = heat.imshow(z.T, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    heat.set_xticks(range(len(live.PHASES)), list(live.PHASES))
    heat.set_yticks(range(len(live.JOINT_NAMES)), live.JOINT_NAMES, fontsize=7.5)
    phase_index = list(live.PHASES).index(card["top"]["phase"])
    heat.add_patch(plt.Rectangle((phase_index - 0.5, card["top"]["joint"] - 0.5), 1, 1, fill=False, edgecolor=INK, lw=2))
    heat.set_title("Deviation vs this player's references (z), joint x phase")
    bar = fig.colorbar(image, ax=heat, fraction=0.05, pad=0.02)
    bar.set_label("less than usual  <  0  <  more than usual", color=MUTED)
    for spine in heat.spines.values():
        spine.set_visible(False)
    times = preprocess.GRID48
    row = RELEASE_ROW
    for reference in data["references"]:
        draw_skeleton(body, reference[row], colour=FAINT, lw=1.0)
    draw_skeleton(body, query[row], lw=2)
    joint = card["top"]["joint"]
    body.add_patch(plt.Circle(query[row, joint, :2], 0.12, fill=False, edgecolor=INK, lw=2))
    body.set_title("At release: the shot (colour) over its 10 references (grey)")
    tidy(body)
    fig.suptitle(f"One SPL shot ({player} {trial}) with a 20 deg elbow flare, through the app's card with frozen V1 upper: score {card['score']:.0f}, "
                 f"flagged {card['top']['name']} in {card['top']['phase']}", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    return save(fig, "deviation_heatmap", {"data": f"outputs/pose/protocol/{player}_fixed_seed0.npz: its 10 references and the elbow_flare 20 query of {trial}",
                                           "score": round(float(card["score"]), 1), "top": card["top"], "sentence": card["sentence"],
                                           "note": "the frozen fits saw all 5 SPL players: an illustration of the card, not a test"})


# ---------------------------------------------------------------- 6. view shift

def make_views():
    sources = {"B2": ("motionbert_generalisation.json", "B2"), "A": ("upper_body.json", "a"), "block 1": ("combined_models.json", "mb-frozen-block1:pooled"),
               "V1 upper": ("deep_last.json", "v1-upper")}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    values = {}
    for name, (file, key) in sources.items():
        curve = load_json(file)["view_shift"][key]
        turns = sorted(curve, key=float)
        x = np.array([float(t) for t in turns])
        auc = np.array([curve[t]["auc"] for t in turns])
        low, high = np.array([curve[t]["ci"][0] for t in turns]), np.array([curve[t]["ci"][1] for t in turns])
        ax.fill_between(x, low, high, color=SCORER_COLOURS[name], alpha=0.15, linewidth=0)
        ax.plot(x, auc, color=SCORER_COLOURS[name], lw=2, marker="o", ms=4)
        ax.text(46, auc[-1], f"{name} {auc[-1]:.3f}", va="center", fontsize=8.5, color=INK)
        values[name] = {"source": f"{file}: view_shift/{key}", **{t: round(curve[t]["auc"], 4) for t in turns}}
    ax.set_xlim(-1, 58)
    ax.set_xticks([0, 10, 20, 30, 45])
    ax.set_xlabel("camera turned from the enrolment view (degrees)")
    ax.set_ylabel("mean fault AUC (SPL)")
    ax.set_title("Fault detection as the camera turns away from the enrolment view (SPL, 10 references; bands: 95% CI)")
    grid_lines(ax)
    fig.tight_layout()
    return save(fig, "view_shift", {"values": values})


# ---------------------------------------------------------------- 7. failure gallery

def reason(row, references):
    """One line from what the data shows: the card's flagged joint and phase, and for a fault, how far it moved the arm against the
    player's own shot-to-shot spread."""
    top = row["top"]
    flagged = f"card flags {top['name']} {top['direction']} in {top['phase']} (z {top['z']:.1f})"
    if row["fault"] == "clean":
        return f"Clean shot scored {row['score']:.0f}: {flagged}"
    from courtvision.pose import final_tests
    function, _ = final_tests.ARM[row["fault"]]
    window = row["window"]
    moved = np.linalg.norm(function(window, row["size"])[0][:, [8, 10], :2] - window[:, [8, 10], :2], axis=-1).max()
    spread = np.median(np.std(references[:, :, [8, 10], :2], axis=0).mean(-1))
    return (f"Flare scored {row['score']:.0f}: it moves the shooting elbow and wrist by at most {moved:.2f} torso lengths, "
            f"only {moved / spread:.1f}x this player's own shot-to-shot spread there ({spread:.2f})")


def make_gallery(count=3):
    data = dev_scores()
    rows = [r for r in data["rows"] if r["scorer"] == "V1 upper"]
    clean = sorted([r for r in rows if r["fault"] == "clean"], key=lambda r: r["score"])[:count]
    flares = [r for r in rows if r["fault"] == "elbow_flare" and r["size"] == 20]
    flares = sorted(flares, key=lambda r: -r["score"])[:count]
    picked = clean + flares
    clean_by_uid = {r["shot_uid"]: r["window"] for r in rows if r["fault"] == "clean"}
    phases = len(STRIP_TIMES)
    fig = plt.figure(figsize=(13, 2.5 * count + 1.2))
    grid = fig.add_gridspec(count, 2 * phases + 1, width_ratios=[1] * phases + [0.35] + [1] * phases, hspace=0.75, wspace=0.05,
                            left=0.02, right=0.98, top=1 - 1.15 / (2.5 * count + 1.2), bottom=0.02)
    lines = []
    for k, row in enumerate(picked):
        line, column = k % count, (0 if k < count else phases + 1)
        references = data["references"][row["group"]]
        text = reason(row, references)
        lines.append({"shot_uid": row["shot_uid"], "group": row["group"], "fault": row["fault"], "size": row["size"],
                      "score": round(row["score"], 1), "reason": text})
        axes = [fig.add_subplot(grid[line, column + p]) for p in range(phases)]
        for ax, (phase, moment) in zip(axes, STRIP_TIMES.items()):
            frame = int(np.argmin(np.abs(preprocess.GRID48 - moment)))
            for reference in references:
                draw_skeleton(ax, reference[frame], colour=FAINT, lw=0.8)
            if row["fault"] != "clean":
                draw_skeleton(ax, clean_by_uid[row["shot_uid"]][frame], colour=MUTED, lw=1.0, alpha=0.6)
            draw_skeleton(ax, row["window"][frame], lw=1.8)
            tidy(ax)
            ax.text(0.5, -0.04, phase, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=MUTED)
        kind = "clean" if row["fault"] == "clean" else "20 deg flare"
        first, rest = text.split(": ", 1)
        axes[0].text(0.0, 1.06, f"{k + 1}. {row['group']}, {kind}, score {row['score']:.0f}\n{rest}", transform=axes[0].transAxes,
                     fontsize=7.6, color=INK, ha="left", va="bottom", wrap=True)
    fig.text(0.02, 1 - 0.25 / (2.5 * count + 1.2), "Where V1 upper was clearly wrong: development data (old own footage), not the final tests",
             fontsize=10.5, color=INK, va="top")
    fig.text(0.02, 1 - 0.62 / (2.5 * count + 1.2), "Left: the 3 lowest-scored clean shots (no synthetic fault added; a low score can be a real "
             "difference in that shot). Right: the 3 highest-scored 20 deg elbow flares.  Colour: the shot; dark grey: the same shot before "
             "the flare; light grey: the player's 10 references.", fontsize=8, color=MUTED, va="top")
    return save(fig, "failure_gallery", {"data": "dev_scores (old own adaptation shots), frozen V1 upper", "shots": lines})


# ---------------------------------------------------------------- 8. speed against accuracy

MODEL_COLOURS = {"lite-general": BLUE, "lite-court": ORANGE, "accurate": AQUA, "max": YELLOW}
BACKEND_MARKERS = {"torch": "o", "tensorrt": "s", "onnx": "^", "openvino": "D", "openvino-int8": "v"}
TASK12_NAMES = {"lite-general-960-torch": "stock-n-960", "lite-general-640-torch": "stock-n-640", "lite-court-960-torch": "own+trackid-960",
                "lite-court-640-torch": "own+trackid-at-640", "accurate-1280-torch": "stock-m-1280", "max-1920-torch": "teacher-1920"}


PANEL_BACKENDS = {"cuda": ("torch", "tensorrt"), "cpu": ("torch", "onnx", "openvino", "openvino-int8")}


def make_speed(clip="practice_session_02_first_180s_1080p.mp4"):
    """PCK as measured only: exports on the single-image path of deploy_eval; PyTorch from task 12's batched path (hollow). A row with no PCK
    measured is left out and listed, never given another row's value."""
    deploy = load_json("deploy_results.json")
    task12 = load_json("distill_results.json")["trackid"]["results"]
    pck = {key: (float(np.mean([row[s]["pck_0.1"] for s in ("indoor", "outdoor", "drone")])), "export path")
           for key, row in deploy["trackid"].items() if not key.endswith("-torch")}
    for key, name in TASK12_NAMES.items():
        pck[key] = (float(np.mean([task12[name][s]["pck_0.1"] for s in ("indoor", "outdoor", "drone")])), "task 12 path")
    teacher = load_json("max_model.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    points, missing = [], []
    for ax, device, title in ((axes[0], "cuda", "GPU (project PC): PyTorch and TensorRT"), (axes[1], "cpu", "CPU (project PC): PyTorch, ONNX, OpenVINO")):
        rows = [r for r in deploy["speed"][device]["pose"] if r["clip"] == clip and r["backend"] in PANEL_BACKENDS[device]]
        if device == "cuda":
            rows += [r for r in teacher["speed"]["pose"] if r["clip"] == clip and not any(
                (q["model"], q["backend"]) == (r["model"], r["backend"]) for q in rows)]
        labelled = set()
        for r in sorted(rows, key=lambda r: r["fps"]):
            key = f"{r['model']}-{r['imgsz']}-{r['backend']}"
            if key not in pck:
                missing.append(f"{key} ({device})")
                continue
            value, path = pck[key]
            colour = MODEL_COLOURS[r["model"]]
            ax.scatter(r["fps"], value, s=64, marker=BACKEND_MARKERS[r["backend"]], facecolor="none" if path == "task 12 path" else colour,
                       edgecolor=colour, linewidth=1.6, zorder=3)
            name = f"{r['model']} {r['imgsz']}"
            if name not in labelled:
                ax.annotate(name, (r["fps"], value), xytext=(-6, 7), textcoords="offset points", fontsize=8, color=INK, ha="right")
                labelled.add(name)
            points.append({"device": device, "model": r["model"], "imgsz": r["imgsz"], "backend": r["backend"], "fps": round(r["fps"], 1),
                           "pck_0.1": round(value, 3), "pck_path": path})
        ax.set_xscale("log")
        ax.set_xlim(0.4, 700)
        ax.set_xlabel("frames per second on the 1080p replay clip (log scale)")
        ax.set_title(title)
        grid_lines(ax, "both")
    axes[0].set_ylabel("TrackID3x3 PCK at 0.1 (mean of 3 scenes)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color=MUTED, label=b) for b, m in BACKEND_MARKERS.items()] + \
              [Line2D([], [], marker="o", ls="", markerfacecolor="none", color=MUTED, label="hollow: PCK from task 12's PyTorch path")]
    fig.legend(handles=handles, loc="lower center", ncols=6, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.01, -0.12, f"Not shown, no PCK measured: {len(set(missing))} rows (the 640 px exports, max on TensorRT; listed in figures.json). "
             "Max is for display only: the score never uses it.", fontsize=7.5, color=MUTED)
    fig.suptitle("Pose models: speed against keypoint accuracy, per backend", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    return save(fig, "speed_vs_accuracy", {"source": "data/pose/deploy_results.json speed/{cuda,cpu}/pose (clip " + clip + ") and trackid (exports); "
                                           "PyTorch PCK: distill_results.json trackid (task 12 path); max speed: max_model.json",
                                           "points": points, "not_shown_no_pck": sorted(set(missing))})


FIGURES = {"development": make_development, "scores": make_scores, "tsne": make_tsne, "deviation": make_deviation, "views": make_views,
           "gallery": make_gallery, "speed": make_speed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", default=list(FIGURES), choices=list(FIGURES))
    args = parser.parse_args()
    style()
    info = json.loads(INFO_JSON.read_text(encoding="utf-8")) if INFO_JSON.is_file() else {}
    for name in args.figures:
        info[name] = FIGURES[name]()
        if FINGERPRINT_NOTES:
            info["frozen_fingerprint_notes"] = {**info.get("frozen_fingerprint_notes", {}), **FINGERPRINT_NOTES}
        INFO_JSON.write_text(json.dumps(info, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
