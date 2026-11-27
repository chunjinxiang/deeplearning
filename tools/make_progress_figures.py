"""Development progress in numbers: five charts of the pose part, from saved results only.

No model is run and no test set is read: every value comes from a committed result file (data/pose/, plus the live-select results in
docs/data/live_select_v1/), and every value's file and key go in docs/figures/progress/progress.json.

Rules for every chart: one test per axis (a second test gets its own panel), the test and its n in the panel title, dropped or failed
attempts in grey, a dashed 0.5 line on AUC axes, and a short note on the step behind each improvement.

  a_spl_scorers.png      scorer development on SPL motion capture (random camera), in the order built; held-out fault types apart
  b_real_footage.png     the same scorers on old own footage (development), then the locked online test (run once after the freeze)
  c_pose_models.png      pose models: Lite distillation and Accurate fine-tunes on TrackID3x3, and COCO retention against the rule
  d_deploy_speed.png     frames per second by backend, GPU and CPU
  e_live_selection.png   live dashboard: keeping the selected shooter, base code vs the new selection code

Usage, from the project root: python tools/make_progress_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from tools import make_figures as mf  # noqa: E402   (same palette, style and saved-result sources as the other pose figures)

OUT = ROOT / "docs/figures/progress"
DATA = ROOT / "data/pose"
LIVE_SELECT = ROOT / "docs/data/live_select_v1/results_b.json"
DEFAULT, OPTION, DROPPED, INK, MUTED, SURFACE = mf.BLUE, mf.ORANGE, mf.FAINT, mf.INK, mf.MUTED, mf.SURFACE
STATUS = {"default": DEFAULT, "option": OPTION, "dropped": DROPPED}
LEGEND = [Patch(facecolor=DEFAULT, label="chosen default"), Patch(facecolor=OPTION, label="kept as an option"),
          Patch(facecolor=DROPPED, label="dropped / failed")]
RECORD = {}


def save(fig, name, values):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    RECORD[name] = {"file": f"docs/figures/progress/{name}.png", "values": values}
    print(f"{name}: {(OUT / f'{name}.png').stat().st_size / 1e3:.0f} kB", flush=True)


def chance(ax, low):
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.5, -0.9, " chance 0.5", fontsize=7.5, color=MUTED, va="center")
    ax.set_xlim(low, 1.0)


def bars(ax, rows, low=0.45, value_format="{:.3f}"):
    """Horizontal bars, first row on top; each row: label, value, status, note."""
    y = np.arange(len(rows))[::-1]
    for yi, row in zip(y, rows):
        ax.barh(yi, row["value"] - low, left=low, height=0.62, color=STATUS[row["status"]], edgecolor=SURFACE,
                hatch=row.get("hatch"), linewidth=0.6)
        note = f"   {row['note']}" if row.get("note") else ""
        ax.text(row["value"] + 0.004, yi, value_format.format(row["value"]) + note, va="center", fontsize=7.8,
                color=INK if row["status"] != "dropped" else MUTED)
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-1.3, len(rows) - 0.4)
    mf.grid_lines(ax, "x")


# ---------------------------------------------------------------- a. SPL scorer development

SPL_STEPS = {   # notes on the step behind each change, from pose_02's development timeline
    "B0 raw distance": "first baseline: raw joint distance",
    "B1 angle DTW": "joint angles + time warping",
    "B3 autoencoder": "learned latent: no better than chance",
    "B2": "PCA + Mahalanobis, whole body: best early scorer",
    "v1 CNN": "own deep model (contrastive): ignored the arms",
    "masked CNN": "masked objective: no gain",
    "v2 transformer": "own transformer, masked-motion pre-training: no gain",
    "MotionBERT frozen": "pretrained MotionBERT features",
    "MotionBERT fine-tuned": "fine-tuning lost ground (best of 3)",
    "block 1": "early layer (block 1) keeps joint detail",
    "A (upper body)": "focus on the upper body: largest SPL gain",
    "V1 upper": "block 1 with legs masked (default after the locked test)",
    "V1 upper + A (fusion)": "both combined",
    "V3-early": "fine-tuned on own footage: no gain",
}
BASELINES = [("B0 raw distance", "B0-raw-distance"), ("B1 angle DTW", "B1-angle-DTW"), ("B3 autoencoder", "B3-autoencoder-latent")]
STATUS_OF = {"default": "default", "option": "option", "ablation": "dropped"}


def make_spl():
    summary = pd.read_csv(DATA / "results_summary.csv")
    summary = summary[(summary.k == 10) & (summary.condition == "random")].drop_duplicates("model", keep="last").set_index("model").mean_auc
    held = pd.read_csv(DATA / "results_lofo.csv")
    held = held[held.condition == "random"].groupby("model").auc.mean()
    rows, lofo, v3_aug = [], [], None
    for label, key in BASELINES:
        rows.append(dict(label=label, value=float(summary[key]), status="dropped", note=SPL_STEPS[label],
                         source=f"data/pose/results_summary.csv random k=10: {key}"))
    for label, (kind, names), _own, status in mf.STORY:
        if kind == "held_out":
            lofo.append(dict(label=label, value=float(held[names]), status="dropped", source=f"data/pose/results_lofo.csv random: {names}"))
            continue
        if kind == "best_of":
            best = max(names, key=lambda n: summary[n])
            value, source = float(summary[best]), f"data/pose/results_summary.csv random k=10: best of {', '.join(names)}"
        else:
            value, source = float(np.mean([summary[n] for n in names])), f"data/pose/results_summary.csv random k=10: {', '.join(names)}"
        if label == "V3-aug":       # scored on 2 SPL players only: a different test, kept off this axis
            v3_aug = dict(value=value, source=source)
            continue
        rows.append(dict(label=label, value=value, status=STATUS_OF[status], note=SPL_STEPS.get(label, ""), source=source))
    lofo.insert(0, dict(label="B2 (reference)", value=float(held["B2-PCA-Mahalanobis"]), status="option",
                        source="data/pose/results_lofo.csv random: B2-PCA-Mahalanobis"))
    lofo[1]["note"], lofo[2]["note"] = "trained on 4 fault types: failed on the 5th", "lifting to 3D shrank the faults"
    fig, (main, side) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.45})
    bars(main, rows)
    chance(main, 0.45)
    main.set_title("SPL motion capture, random camera per shot: fault AUC\n583 free throws of 5 players, leave one player out, "
                   "10 references; top to bottom = order built")
    bars(side, lofo)
    chance(side, 0.45)
    side.set_title("Different test: held-out fault types (SPL)\neach fault type left out of training in turn")
    main.set_xlabel("fault-detection AUC")
    side.set_xlabel("fault-detection AUC")
    fig.legend(handles=LEGEND, loc="lower center", ncols=3, bbox_to_anchor=(0.4, -0.05))
    fig.text(0.01, -0.07, f"Not shown: V3-aug {v3_aug['value']:.3f}, scored on 2 SPL players only (a different test). "
             "Source: data/pose/results_summary.csv and results_lofo.csv (rows as in docs/figures/figures.json).", fontsize=7.5, color=MUTED)
    save(fig, "a_spl_scorers", {"spl_random_k10": rows, "held_out_faults": lofo, "not_shown_v3_aug_2_players": v3_aug})


# ---------------------------------------------------------------- b. real footage

def make_real():
    deep = mf.load_json("deep_last.json")
    combined = mf.load_json("combined_models.json")
    own = deep["own"]
    groups = deep["own_baselines"]["later_shots"]
    dev = [
        dict(label="B2", value=deep["own_baselines"]["b2"], status="option", note="whole body: near chance on real shots",
             source="data/pose/deep_last.json: own_baselines/b2"),
        dict(label="block 1", value=mf.dig(combined, "own_footage/mb-frozen-block1:pooled/best/mean_auc"), status="dropped",
             note="best MotionBERT layer on SPL, failed the own-footage gate", source="data/pose/combined_models.json: own_footage/mb-frozen-block1:pooled/best/mean_auc"),
        dict(label="A (upper body)", value=deep["own_baselines"]["a"], status="option", note="upper body only: best here",
             source="data/pose/deep_last.json: own_baselines/a"),
        dict(label="V1 full body", value=own["v1"]["overall"]["auc"], status="dropped", source="data/pose/deep_last.json: own/v1/overall/auc"),
        dict(label="V1 crop", value=own["v1-crop"]["overall"]["auc"], status="dropped", source="data/pose/deep_last.json: own/v1-crop/overall/auc"),
        dict(label="V1 upper crop", value=own["v1-upper-crop"]["overall"]["auc"], status="dropped",
             source="data/pose/deep_last.json: own/v1-upper-crop/overall/auc"),
        dict(label="V2", value=own["v2"]["overall"]["auc"], status="dropped", source="data/pose/deep_last.json: own/v2/overall/auc"),
        dict(label="V1 upper", value=own["v1-upper"]["overall"]["auc"], status="default", note="legs masked: below A here, kept as candidate",
             source="data/pose/deep_last.json: own/v1-upper/overall/auc"),
        dict(label="V1 upper + A", value=own["fusion"]["overall"]["auc"], status="option", source="data/pose/deep_last.json: own/fusion/overall/auc"),
    ]
    online = mf.load_json("final_tests.json")["online"]
    scorers, checks = online["scorers"], online["rule"]["checks"]
    later = sum(online["later_shots"].values())
    usable = sum(r["usable"] for r in online["shots"].values())
    v1 = checks["V1 upper"]
    locked = [
        dict(label="A (classical reference)", value=scorers["A"]["arm_auc"], status="option", note="the bar every candidate had to beat",
             source="data/pose/final_tests.json: online/scorers/A/arm_auc"),
        dict(label="V1 upper", value=v1["arm_auc"], status="default",
             note=f"+{v1['difference']:.3f} vs A (95% CI +{v1['ci'][0]:.3f} to +{v1['ci'][1]:.3f}): new default",
             source="data/pose/final_tests.json: online/rule/checks/V1 upper"),
        dict(label="V1 upper + A", value=checks["V1 upper + A"]["arm_auc"], status="option", note="passed: the Deep option",
             source="data/pose/final_tests.json: online/rule/checks/V1 upper + A"),
        dict(label="A-real (refit on real)", value=checks["A-real"]["arm_auc"], status="dropped", note="passed, not chosen",
             source="data/pose/final_tests.json: online/rule/checks/A-real"),
        dict(label="V3-early", value=checks["V3-early"]["arm_auc"], status="dropped", note="failed the rule",
             source="data/pose/final_tests.json: online/rule/checks/V3-early"),
        dict(label="V3-aug", value=checks["V3-aug"]["arm_auc"], status="dropped", note="failed the rule",
             source="data/pose/final_tests.json: online/rule/checks/V3-aug"),
        dict(label="B2 (full body)", value=scorers["B2"]["arm_auc"], status="dropped", hatch="////",
             note="not eligible under the pre-registered rule", source="data/pose/final_tests.json: online/scorers/B2/arm_auc"),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"wspace": 0.55})
    bars(left, dev)
    chance(left, 0.45)
    left.set_title(f"Old own footage (development): synthetic arm faults\n{sum(groups.values())} later shots of 3 player groups, "
                   "10 references each")
    bars(right, locked)
    chance(right, 0.45)
    right.set_title(f"Locked online test, run once after the 10 Nov freeze: arm faults\n3 new shooters, {later} later shots "
                    f"({usable} usable), rule: beat A")
    for ax in (left, right):
        ax.set_xlabel("arm-fault AUC")
    fig.legend(handles=LEGEND, loc="lower center", ncols=3, bbox_to_anchor=(0.45, -0.06))
    fig.text(0.01, -0.09, "A-real was refitted on real footage including the own shots, so it has no development bar. "
             "Sources: data/pose/deep_last.json, combined_models.json, final_tests.json.", fontsize=7.5, color=MUTED)
    save(fig, "b_real_footage", {"own_footage_development": dev, "locked_online_test": locked,
                                 "online_counts": {"later_shots": later, "usable_shots": usable}})


# ---------------------------------------------------------------- c. pose models

def make_pose_models():
    distill = mf.load_json("distill_results.json")["trackid"]["results"]
    general = mf.load_json("generality_results.json")
    trackid, coco = general["trackid"], general["coco"]
    lite = [
        ("stock yolo11n-pose", "stock-n-960", "dropped", "stock Lite"),
        ("distilled, own footage only", "own-960", "dropped", "teacher labels on own footage: no gain"),
        ("distilled, own + TrackID frames", "own+trackid-960", "default", "teacher labels on court frames: Lite model"),
    ]
    lite_rows = [dict(label=label, mean=distill[key]["mean_of_subsets"]["pck_0.1"], outdoor=distill[key]["outdoor"]["pck_0.1"],
                      status=status, note=note, source=f"data/pose/distill_results.json: trackid/results/{key}/(mean_of_subsets, outdoor)/pck_0.1")
                 for label, key, status, note in lite]
    accurate = [("stock yolo11m-pose", "stock-m-1280", "default", "used for scoring"),
                ("M2 (fine-tune)", "m2-1280", "dropped", "failed COCO rule"),
                ("M3 (more COCO replay)", "m3-1280", "option", "passed; display only")]
    acc_rows = [dict(label=label, value=trackid[key]["outdoor"]["pck_0.1"], status=status, note=note,
                     source=f"data/pose/generality_results.json: trackid/{key}/outdoor/pck_0.1") for label, key, status, note in accurate]
    decision, decision_m3 = general["decision"], general["decision_m3"]
    coco_rows = [dict(label="stock yolo11m-pose", value=coco["stock-m-1280"]["pose_ap"], status="default", source="generality_results.json: coco/stock-m-1280"),
                 dict(label="M2", value=coco["m2-1280"]["pose_ap"], status="dropped", source="generality_results.json: coco/m2-1280"),
                 dict(label="M3", value=coco["m3-1280"]["pose_ap"], status="option", source="generality_results.json: coco/m3-1280")]
    rule = decision_m3["m3"]["stock_coco_ap"] - 0.03
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"wspace": 0.55, "width_ratios": [1.25, 1, 0.75]})
    ax = axes[0]
    y = np.arange(len(lite_rows))[::-1]
    for yi, row in zip(y, lite_rows):
        colour = STATUS[row["status"]]
        ax.barh(yi + 0.17, row["mean"], height=0.32, color=colour, edgecolor=SURFACE)
        ax.barh(yi - 0.17, row["outdoor"], height=0.32, color=colour, edgecolor=SURFACE, hatch="////", alpha=0.75)
        ax.text(row["mean"] + 0.01, yi + 0.17, f"{row['mean']:.3f} mean of indoor and outdoor", va="center", fontsize=7.6, color=INK)
        ax.text(row["outdoor"] + 0.01, yi - 0.17, f"{row['outdoor']:.3f} outdoor", va="center", fontsize=7.6, color=MUTED)
        ax.text(0.01, yi + 0.45, row["note"], fontsize=7.2, color=MUTED, style="italic")
    ax.set_yticks(y, [r["label"] for r in lite_rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, 1.05)
    ax.set_title("Lite model: TrackID3x3 test, PCK@0.1\nindoor 1,124 + outdoor 3,600 images (hatched: outdoor)")
    acc = axes[1]
    bars(acc, acc_rows, low=0.0, value_format="{:.3f}")
    acc.set_xlim(0, 1.45)
    acc.set_title("Accurate model: TrackID3x3 outdoor, PCK@0.1\n3,600 images, 1280 px")
    cc = axes[2]
    bars(cc, coco_rows, low=0.0, value_format="{:.3f}")
    cc.set_yticks(np.arange(len(coco_rows))[::-1], ["stock", "M2", "M3"])
    cc.axvline(rule, color=INK, lw=1.0)
    cc.text(rule, -0.9, f" rule ≥ {rule:.3f}", fontsize=7.5, color=INK, va="center")
    cc.set_xlim(0, 0.5)
    cc.set_title("Forgetting check: COCO val2017 pose AP\n(Accurate, 1280 px; rule = stock − 0.03)")
    for a in axes:
        mf.grid_lines(a, "x")
        a.set_xlabel("PCK@0.1" if a is not cc else "pose AP")
    fig.legend(handles=[Patch(facecolor=DEFAULT, label="used for scoring / chosen"), Patch(facecolor=OPTION, label="kept (display only)"),
                        Patch(facecolor=DROPPED, label="dropped / failed")], loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.01, -0.14, f"Lite L2 (COCO replay) failed its own COCO rule ({decision['l2']['coco_ap']:.3f} < 0.315) and the replay test. "
             "Sources: data/pose/distill_results.json, generality_results.json (decision, decision_m3).", fontsize=7.5, color=MUTED)
    save(fig, "c_pose_models", {"lite_trackid": lite_rows, "accurate_trackid_outdoor": acc_rows, "coco_pose_ap": coco_rows,
                                "coco_rule": rule, "l2_coco_ap": decision["l2"]["coco_ap"]})


# ---------------------------------------------------------------- d. deployment speed

BACKENDS = {"torch": "PyTorch", "onnx": "ONNX", "openvino": "OpenVINO", "openvino-int8": "OV INT8", "tensorrt": "TensorRT"}


def make_speed():
    speed = mf.load_json("deploy_results.json")["speed"]
    clip = "practice_session_02_first_180s_1080p.mp4"
    models = [("lite-court", 640, "Lite 640 px (live)"), ("lite-court", 960, "Lite 960 px (files)"), ("accurate", 1280, "Accurate 1280 px")]
    panels = [("cuda", ["torch", "tensorrt"], f"GPU: {speed['cuda']['machine']['gpu']}"),
              ("cpu", ["torch", "onnx", "openvino", "openvino-int8"], "CPU only: Intel desktop CPU, no GPU")]
    values = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1.5]})
    for ax, (device, backends, title) in zip(axes, panels):
        rows = {(r["model"], r["imgsz"], r["backend"]): r for r in speed[device]["pose"] if r["clip"] == clip}
        width = 0.8 / len(backends)
        ticks, labels = [], []
        for m, (model, size, label) in enumerate(models):
            for b, backend in enumerate(backends):
                row = rows.get((model, size, backend))
                x = m + (b - (len(backends) - 1) / 2) * width
                ticks.append(x)
                labels.append(BACKENDS[backend])
                if row is None:
                    ax.text(x, 1, "no export", rotation=90, ha="center", va="bottom", fontsize=7, color=MUTED)
                    continue
                base = rows[(model, size, "torch")]["fps"]
                colour = MUTED if backend == "torch" else DEFAULT if row["fps"] > base else DROPPED
                ax.bar(x, row["fps"], width * 0.92, color=colour, edgecolor=SURFACE)
                ax.text(x, row["fps"] * 1.04, f"{row['fps']:.0f}", ha="center", va="bottom", fontsize=7.4, color=INK)
                values[f"{device}/{model}-{size}/{backend}"] = dict(fps=row["fps"], source=f"data/pose/deploy_results.json: speed/{device}/pose "
                                                                    f"({model}, {size}, {backend}, {clip})")
        ax.set_xticks(ticks, labels, rotation=90, fontsize=7.4)
        for m, (_model, _size, label) in enumerate(models):
            ax.text(m, -0.25, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 800)
        ax.set_ylabel("frames per second (log scale)")
        ax.set_title(f"{title}\npose model only, 300 frames of a 1080p practice clip")
        mf.grid_lines(ax, "y")
        handles = [Patch(facecolor=MUTED, label="PyTorch (start)"), Patch(facecolor=DEFAULT, label="faster export")]
        handles += [Patch(facecolor=DROPPED, label="slower than PyTorch")] if device == "cpu" else []
        ax.legend(handles=handles, loc="upper right", fontsize=7.5)
    fig.text(0.01, -0.2, "OV INT8 = OpenVINO INT8. The Accurate model has no INT8 export. Source: data/pose/deploy_results.json (speed).",
             fontsize=7.5, color=MUTED)
    save(fig, "d_deploy_speed", values)


# ---------------------------------------------------------------- e. live selection

def make_live():
    runs = {r["run"]: r for r in json.loads(LIVE_SELECT.read_text(encoding="utf-8"))["runs"]}
    cases = [("s02", 30, "Session 02, 1 player, 30 fps"), ("s02", 10, "Session 02, 1 player, 10 fps"),
             ("s01", 30, "Session 01, 2 players, 30 fps"), ("s01", 10, "Session 01, 2 players, 10 fps")]
    values = []
    fig, (share, picks) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": 0.55})
    y = np.arange(len(cases))[::-1]
    for yi, (clip, fps, label) in zip(y, cases):
        base, new = runs[f"{clip}_base_{fps}"], runs[f"{clip}_new_{fps}"]
        values.append(dict(case=label, base_share=base["share_selected"], new_share=new["share_selected"], base_picks=base["picks_needed"],
                           new_picks=new["picks_needed"], wrong_switches=[base["wrong_switches"], new["wrong_switches"]],
                           source=f"docs/data/live_select_v1/results_b.json: runs {clip}_base_{fps}, {clip}_new_{fps}"))
        for ax, key, fmt in ((share, "share_selected", "{:.0%}"), (picks, "picks_needed", "{:d}")):
            ax.barh(yi + 0.18, base[key], 0.34, color=DROPPED, edgecolor=SURFACE)
            ax.barh(yi - 0.18, new[key], 0.34, color=DEFAULT, edgecolor=SURFACE)
            ax.text(base[key], yi + 0.18, " " + fmt.format(base[key]), va="center", fontsize=7.6, color=MUTED)
            ax.text(new[key], yi - 0.18, " " + fmt.format(new[key]), va="center", fontsize=7.6, color=INK)
    for ax in (share, picks):
        ax.set_yticks(y, [c[2] for c in cases])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        mf.grid_lines(ax, "x")
    share.set_xlim(0, 1.05)
    share.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    share.set_title("Frames with the shooter still selected\n180 s replays of old own footage through the dashboard")
    picks.set_title("Times the shooter had to be selected again\n(same replays; wrong switches: 0 in every run)")
    picks.set_xlim(0, 36)
    fig.legend(handles=[Patch(facecolor=DROPPED, label="before: base code"),
                        Patch(facecolor=DEFAULT, label="after: shirt-colour re-find, overlap and 1 s rules")],
               loc="lower center", ncols=2, bbox_to_anchor=(0.45, -0.08))
    fig.text(0.01, -0.12, "Source: docs/data/live_select_v1/results_b.json (case b, harness scripts/validate_live_selection.py).",
             fontsize=7.5, color=MUTED)
    save(fig, "e_live_selection", values)


def main():
    mf.style()
    for make in (make_spl, make_real, make_pose_models, make_speed, make_live):
        make()
    (OUT / "progress.json").write_text(json.dumps(RECORD, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
