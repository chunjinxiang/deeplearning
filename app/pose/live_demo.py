"""OpenCV live demo of the pose engine: webcam or video, click a player to follow, feedback after each shot.

Run from the project root (pose environment):
    python -m app.pose.live_demo --source 0                        # laptop webcam, with lite-general (stock yolo11n-pose)
    python -m app.pose.live_demo --source videos/clip.mp4          # a recording at real speed, with lite-court (task 12)
    python -m app.pose.live_demo --source 0 --model accurate       # stock yolo11m-pose
    python -m app.pose.live_demo --source clip.mp4 --model lite-general     # stock Lite on a video file
    python -m app.pose.live_demo --source clip.mp4 --model max --backend tensorrt   # yolo11x-pose, video files only

Mouse: left click = follow that player; right click = back to automatic choice.
Keys: E = enrol a new player (name and shooting hand are typed in the terminal), Y / N = answer the
enrolment review, A = accept the "Looks like ..." suggestion, P = next profile, C = clear the selection,
Q = quit. See app/pose/README.md.
"""
import argparse
import textwrap
import time

import cv2
import numpy as np

from app.pose import engine
from courtvision.pose import deploy, live
from courtvision.pose.extract import EDGES
from courtvision.pose.preprocess import GRID48

WINDOW = "CourtVision pose - live"
DISPLAY_WIDTH = 1280
LINES = list(EDGES) + [(0, 5), (0, 6)]               # body, plus the head drawn from the nose to the shoulders
COLOURS = {"selected": (0, 200, 255), "shooter": (60, 220, 60), "other": (150, 150, 150)}   # BGR
TEXT, PANEL, ALERT = (240, 240, 240), (30, 30, 30), (60, 60, 230)
HELP = "Left click: follow player   Right click / C: automatic   E: enrol   Y/N: review   A: accept   P: profile   Q: quit"
PREVIEW_TIMES = {"load": -0.6, "release": 0.0, "follow-through": 0.25}


def put(image, text, origin, scale=0.55, colour=TEXT, thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def panel(image, x1, y1, x2, y2, alpha=0.65):
    region = image[y1:y2, x1:x2]
    image[y1:y2, x1:x2] = (region * (1 - alpha) + np.array(PANEL) * alpha).astype(np.uint8)


def draw_person(image, keypoints, scale, role):
    colour, thick = COLOURS[role], (3 if role != "other" else 1)
    points = keypoints[:, :2] * scale
    seen = keypoints[:, 2] >= 0.3
    for i, j in LINES:
        if seen[i] and seen[j]:
            cv2.line(image, tuple(points[i].astype(int)), tuple(points[j].astype(int)), colour, thick, cv2.LINE_AA)
    for i in np.flatnonzero(seen[5:]) + 5:
        cv2.circle(image, tuple(points[i].astype(int)), 3 if role != "other" else 2, colour, -1, cv2.LINE_AA)


def bars_of(card, show_legs=False):
    """The bars on the score card. The legs bar is off by default: it has no evidence behind it, and it reads 0 on normal
    multi-spot shots."""
    return {**card["phases"], **({"legs": card["legs"]} if show_legs and "legs" in card else {})}


def draw_card(image, card, show_legs=False):
    """Score card (bottom right): score, the four phase bars and the feedback sentence."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = w - 480, h - 250, w - 15, h - 40
    bars = bars_of(card, show_legs)
    panel(image, x1, y1, x2, y2)
    put(image, f"{card['player']}: consistency {card['score']:.0f}/100", (x1 + 12, y1 + 30), 0.8, TEXT, 2)
    for i, (phase, value) in enumerate(bars.items()):
        y = y1 + 55 + 24 * i
        put(image, phase, (x1 + 12, y + 12), 0.5)
        cv2.rectangle(image, (x1 + 140, y), (x1 + 140 + 200, y + 14), (90, 90, 90), 1)
        cv2.rectangle(image, (x1 + 140, y), (x1 + 140 + int(2 * value), y + 14), (60, 200, 60), -1)
        put(image, f"{value:.0f}", (x1 + 350, y + 12), 0.5)
    for i, line in enumerate(textwrap.wrap(card["sentence"], 46)[:3]):
        put(image, line, (x1 + 12, y1 + 170 + 20 * i), 0.5)


def draw_pose(image, pose, origin, scale):
    """A normalised pose [17, 3] (torso lengths, y up) as a small stick figure around ``origin``."""
    points = np.column_stack([origin[0] + scale * pose[:, 0], origin[1] - scale * pose[:, 1]])
    for i, j in LINES:
        if np.isfinite(points[[i, j]]).all():
            cv2.line(image, tuple(points[i].astype(int)), tuple(points[j].astype(int)), (0, 200, 255), 1, cv2.LINE_AA)


def draw_review(image, review):
    """Enrolment review panel (bottom left): three small poses of the shot and the question to answer."""
    h = image.shape[0]
    x1, y1, x2, y2 = 15, h - 290, 415, h - 40
    panel(image, x1, y1, x2, y2, 0.85)
    if review["kind"] == "candidate":
        title = f"Shot {review['number']}: use it as a reference? Y / N"
        detail = f"{review['accepted']} of {review['target']} accepted, {review['left']} waiting"
    else:
        title = f"Shot {review['number']} looks unusual: keep it? Y / N"
        detail = f"distance {review['distance']:.0f}, usual {review['median']:.0f}, limit {review['limit']:.0f}"
    put(image, title, (x1 + 10, y1 + 24), 0.55, TEXT, 1)
    put(image, detail, (x1 + 10, y1 + 46), 0.48)
    for i, (phase, moment) in enumerate(PREVIEW_TIMES.items()):
        frame = int(np.argmin(np.abs(GRID48 - moment)))
        draw_pose(image, review["window"][frame], (x1 + 70 + 130 * i, y1 + 135), 42)
        put(image, phase, (x1 + 22 + 130 * i, y2 - 12), 0.45)


def draw(frame, overlay, model_name, display_width=DISPLAY_WIDTH, show_legs=False):
    """The frame with skeletons, status panel, messages and the latest score card."""
    scale = min(1.0, display_width / frame.shape[1])
    image = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    for track in sorted(overlay["tracks"], key=lambda t: t["role"] != "other", reverse=False):
        draw_person(image, track["keypoints"], scale, track["role"])
        if track["role"] == "selected":
            x1, y1, x2, y2 = (track["box"] * scale).astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), COLOURS["selected"], 1)
    highlight = overlay.get("highlight")
    if highlight:
        track = next((t for t in overlay["tracks"] if t["id"] == highlight["track"]), None)
        if track is not None:
            centre = tuple((track["keypoints"][highlight["joint"], :2] * scale).astype(int))
            cv2.circle(image, centre, 16, (0, 0, 255), 3, cv2.LINE_AA)
    panel(image, 10, 10, 420, 120)
    put(image, f"{overlay['fps']:.1f} FPS   model: {model_name}", (20, 35))
    put(image, f"player: {overlay['player'] or 'no profile (press E to enrol)'}", (20, 60))
    put(image, f"phase: {overlay['phase']}", (20, 85))
    put(image, f"following: {overlay['selection']}", (20, 110))
    if overlay.get("message"):
        put(image, overlay["message"], (image.shape[1] // 2 - 220, 60), 0.8, ALERT, 2)
    if overlay.get("suggestion"):
        panel(image, 10, 125, 480, 158)
        put(image, overlay["suggestion"]["text"], (20, 148), 0.55, COLOURS["selected"])
    if overlay.get("card"):
        draw_card(image, overlay["card"], show_legs)
    if overlay.get("review"):
        draw_review(image, overlay["review"])
    panel(image, 0, image.shape[0] - 28, image.shape[1], image.shape[0], 0.5)
    put(image, HELP, (10, image.shape[0] - 9), 0.5)
    return image, scale


def describe(event):
    kind = event["type"]
    if kind == "shot_scored":
        return (f"shot scored: {event['player']} {event['score']:.0f}/100 - {event['sentence']} "
                f"(feedback {event['stream_delay_s']:.2f} s after release, compute {event['compute_ms']:.0f} ms)")
    if kind == "release":
        return f"release at {event['time']:.2f} s ({event['side']} arm, elbow {event['elbow']:.0f} deg)"
    return f"{kind}: " + ", ".join(f"{k}={v}" for k, v in event.items() if k != "type")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    parser.add_argument("--model", default=None, choices=[*engine.DETECTORS, *engine.ALIASES, *engine.DISPLAY_MODELS],
                        help="default: lite-court for a video file, lite-general for a webcam or stream; max (yolo11x-pose) is for video files only; "
                             "m3 (video files only): M3 draws the skeleton, stock Accurate's joints are scored")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="detector input size (default: Lite 960 for video files, 640 for webcam or stream; accurate 1280; max 1920)")
    parser.add_argument("--scorer", default="v1-upper", choices=list(engine.SCORERS),
                        help="upper: the upper-body score of task 10g, provisional until the session test; b2: the earlier whole-body score")
    parser.add_argument("--show-legs", action="store_true", help="show the legs bar with the upper-body score; off by default, as it has no evidence behind it")
    parser.add_argument("--profiles-dir", default=str(engine.PROFILES_DIR))
    parser.add_argument("--enrol-shots", type=int, default=live.ENROLMENT_SHOTS, help="shots in a new profile")
    parser.add_argument("--device", default="auto", choices=list(deploy.DEVICES), help="auto: CUDA, then Apple MPS, then CPU")
    parser.add_argument("--backend", default="torch", choices=list(deploy.BACKENDS),
                        help="how the pose model runs: torch, or an export (onnx and openvino on the CPU, tensorrt on an NVIDIA GPU); see tools/setup_demo_machine.md")
    parser.add_argument("--int8", action="store_true", help="with --backend openvino: the INT8 Lite")
    parser.add_argument("--score-norm", default="spread", choices=live.SCORE_NORMS,
                        help="spread: enrolment median + spread; median: the earlier score, for comparison")
    args = parser.parse_args()

    from app.pose import environment
    mismatch = environment.warning()
    if mismatch:
        print(mismatch)
    source = engine.FrameSource(args.source)
    detector, display = engine.make_detectors(args.model, device=args.device, imgsz=args.imgsz, live=not source.is_file, backend=args.backend, int8=args.int8)
    eng = engine.Engine(detector=detector, store=engine.ProfileStore(args.profiles_dir), score_norm=args.score_norm, scorer=args.scorer,
                        display_detector=display)
    eng.prepare_profiles()
    print(f"Source: {args.source} ({source.fps:.0f} fps)  model: {detector.choice} ({detector.name}) at {detector.imgsz} px, {detector.backend} on {detector.device}  "
          f"profiles: {sorted(eng.profiles) or 'none'}")
    if eng.display_only:
        print(engine.DISPLAY_ONLY_NOTE)
    if display is not None:
        print(engine.M3_NOTE)
    print(HELP)
    view = {"scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            chosen = eng.select_player(x / view["scale"], y / view["scale"])
            print("following player track", chosen if chosen is not None else "(nobody in view)")
        elif event == cv2.EVENT_RBUTTONDOWN:
            eng.clear_selection()
            print("automatic player choice")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    started = time.perf_counter()
    try:
        for frame, timestamp in source:
            result = eng.process(frame, timestamp)
            for event in result.events:
                print(describe(event))
            image, view["scale"] = draw(frame, result.overlay, detector.name if display is None else f"{display.name} (drawn), {detector.name} (scored)",
                                        show_legs=args.show_legs)
            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                eng.clear_selection()
                print("automatic player choice")
            elif key in (ord("y"), ord("Y"), ord("n"), ord("N")):
                for event in eng.answer_review(key in (ord("y"), ord("Y"))):
                    print(describe(event))
            elif key in (ord("a"), ord("A")):
                accepted = eng.accept_suggestion()
                print(describe(accepted) if accepted else "nothing to accept")
            elif key in (ord("p"), ord("P")):
                print("active profile:", eng.cycle_profile() or "no profiles yet (press E to enrol)")
            elif key in (ord("e"), ord("E")):
                name = input("Player name: ").strip() or "player"
                hand = input("Shooting hand [right/left]: ").strip().lower() or "right"
                if hand not in ("right", "left"):
                    print("Hand must be right or left; enrolment not started.")
                    continue
                started_enrolment = eng.start_enrolment(name, hand, args.enrol_shots)
                print(started_enrolment["reason"] if started_enrolment["type"] == "enrolment_refused" else describe(started_enrolment) + " - take the shots now")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        source.close()
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    print(f"{source.frames} frames processed in {elapsed:.0f} s ({source.frames / max(elapsed, 1e-6):.1f} fps), "
          f"{source.dropped} dropped to keep real speed")


if __name__ == "__main__":
    main()
