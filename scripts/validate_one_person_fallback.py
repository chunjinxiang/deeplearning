"""One-person pose fallback on real footage (docs/data/one_person_fallback_v1): the pre-registered tests, run once.

1. ``record``: the two-player old own clip (practice_session_01_camera_a_training_360_540, adaptation footage) at 1280x720 JPEG frames, as the
   browser sends them; the real shooting detector and the frozen pose model (1280 px) on every frame, stored with each person's shirt (red or
   navy, from the torso colour) and a contact sheet of the shirt labels to check by eye (local outputs, never committed).
2. ``replay``: the same frames through the dashboard service with the recorded detections, switch off and on:
   - ``asis-red`` / ``asis-navy``: both players in view, red / navy selected;
   - ``red`` / ``navy``: the other player's person boxes and poses removed (ball, hoop and frames unchanged), that player selected.
   The harness selects the player 2 s before each of their labelled shots if not selected (as a user would). Scores use a temporary profile
   of that player's own windows from the other recording 01 clip (practice_session_01_camera_a_first_330s), never this clip.
   For each run: the selected player's shots scored / total, how many pose-only, wrong attributions (a shot of the other player matched to
   the selected one), and the reasons for the rest. Every pose-only match is saved as frames to check by eye (local only).

Never the 6 Nov session, the online videos or the reserved own clips. GPU capped at 13 GB.
Usage: python scripts/validate_one_person_fallback.py record | replay
"""
from pathlib import Path
import argparse
import json
import pickle
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CLIP = 'practice_session_01_camera_a_training_360_540_cfr30.mp4'
PROFILE_CLIP = 'practice_session_01_camera_a_first_330s.mov'
OUT = ROOT / 'outputs/one_person_fallback_v1'
FRAME = (1280, 720)
RESULTS = ROOT / 'docs/data/one_person_fallback_v1/results.json'
RUNS = {'asis-red': ('red', None), 'asis-navy': ('navy', None), 'red': ('red', 'navy'), 'navy': ('navy', 'red')}   # selected, removed


def video_path(args):
    path = Path(args.videos) / CLIP
    if not path.is_file():
        sys.exit(f'{path} not found: pass --videos <folder with the old own clips>')
    return path


def frames(path):
    capture, index = cv2.VideoCapture(str(path)), -1
    while True:
        ok, image = capture.read()
        index += 1
        if not ok:
            break
        jpeg = cv2.imencode('.jpg', cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        yield index, jpeg
    capture.release()


def shirt(image, box, keypoints=None):
    """'red' or 'navy' from the torso colour: the shoulder-hip quad if the pose has it, else the upper-middle of the box."""
    x1, y1, x2, y2 = (int(v) for v in box)
    if keypoints is not None and min(keypoints[i][2] for i in (5, 6, 11, 12)) >= 0.3:
        xs, ys = [keypoints[i][0] for i in (5, 6, 11, 12)], [keypoints[i][1] for i in (5, 6, 11, 12)]
        x1, x2, y1, y2 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
    else:
        h = y2 - y1
        y1, y2 = y1 + int(0.2 * h), y1 + int(0.5 * h)
    crop = image[max(y1, 0):max(y2, y1 + 1), max(x1, 0):max(x2, x1 + 1)]
    if crop.size == 0:
        return 'navy'
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60)
    return 'red' if red.mean() > 0.2 else 'navy'


def record(args):
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from app.live.service import DashboardLiveService
    from app.live.pose import FrozenPoseDetector
    from courtvision.pose.live_assoc import iou
    models, _ = DashboardLiveService('cuda')._load()
    pose = FrozenPoseDetector('cuda')
    pose.imgsz = 1280
    out, sheet = [], []
    for index, jpeg in frames(video_path(args)):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        detections = models.detector.predict(image)
        poses = pose.predict(image)
        for p in poses:
            p['shirt'] = shirt(image, p['box'], p['keypoints'])
        found = []
        for d in detections:
            entry = dict(label=d.label, confidence=float(d.confidence), xyxy=tuple(map(float, d.xyxy)))
            if d.label == 'player':
                best = max(poses, key=lambda p: iou(p['box'], d.xyxy), default=None)
                entry['shirt'] = best['shirt'] if best is not None and iou(best['box'], d.xyxy) >= 0.3 else shirt(image, d.xyxy)
            found.append(entry)
        out.append(dict(detections=found, poses=poses))
        if index % 360 == 0 and len(sheet) < 15:
            canvas = image.copy()
            for p in poses:
                colour = (0, 0, 255) if p['shirt'] == 'red' else (255, 0, 0)
                cv2.rectangle(canvas, tuple(int(v) for v in p['box'][:2]), tuple(int(v) for v in p['box'][2:]), colour, 3)
                cv2.putText(canvas, p['shirt'], (int(p['box'][0]), int(p['box'][1]) - 6), 0, 0.8, colour, 2)
            sheet.append(cv2.resize(canvas, (640, 360)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'recording.pkl', 'wb') as f:
        pickle.dump(out, f)
    rows = [np.hstack(sheet[i:i + 3] + [np.zeros_like(sheet[0])] * (3 - len(sheet[i:i + 3]))) for i in range(0, len(sheet), 3)]
    cv2.imwrite(str(OUT / 'shirt_labels_check.jpg'), np.vstack(rows))
    print(f'recorded {len(out)} frames; shirt-label contact sheet: {OUT / "shirt_labels_check.jpg"}')


def profile_windows(player):
    from courtvision.pose import datasets, shot_detect
    index = shot_detect.load_shot_index()
    labelled = set(json.loads((ROOT / 'data/pose/splits_own.json').read_text(encoding='utf-8'))['adaptation']['labelled'])
    rows = index[index.shot_uid.isin(labelled) & (index.player_id == player) & (index.video_id == PROFILE_CLIP)]
    windows = [w for w in (datasets.own_sequence(r)[0] for r in rows.itertuples()) if w is not None]
    return np.array(windows[:10])


def replay_one(args, name, fallback, recording):
    import torch
    from types import SimpleNamespace
    from app.live.form import ReferenceStore
    from app.live.service import DashboardLiveService
    from courtvision.core import Detection
    from courtvision.pose.live_assoc import iou
    from validate_live_selection import labelled_shots
    player, removed = RUNS[name]
    state = {'frame': 0}
    store = ReferenceStore(tempfile.mkdtemp())
    info = store.save(f'{player} (recording 01, other clip)', 'left' if player == 'navy' else 'right', profile_windows(player), {'test': True})
    keep = lambda thing: removed is None or thing.get('shirt') != removed
    models, factory = DashboardLiveService('cuda')._load()
    models.detector = SimpleNamespace(predict=lambda image: [Detection(d['label'], d['confidence'], d['xyxy']) for d in recording[state['frame']]['detections']
                                                             if d['label'] != 'player' or keep(d)])
    poses = SimpleNamespace(imgsz=1280, predict=lambda image: [dict(box=p['box'], keypoints=p['keypoints']) for p in recording[state['frame']]['poses'] if keep(p)])
    service = DashboardLiveService('cuda', loader=lambda: (models, factory), pose_loader=lambda device: poses, reference_store=store)
    options = {'enabled': True, 'source': 'camera', 'profile_id': info['id'], 'scorer': 'v1-upper', **({'pose_only_fallback': True} if fallback else {})}
    token = service.start('gru', pose_enabled=True, form_options=options)['token']
    shots = labelled_shots(str(Path(args.videos) / CLIP), FRAME[0] / 3840)
    mine = [s for s in shots if s[1] == player]
    picks, pose_only_frames = 0, {}
    for index, jpeg in frames(video_path(args)):
        state['frame'] = index
        t = index / 30
        view = service.frame(token, t, jpeg)
        pose = view['pose']
        upcoming = next((s for s in mine if s[2] - 2.0 <= t <= s[2]), None)
        if upcoming and pose['selected_box'] is None and pose['people']:
            stored = next(iter(upcoming[4].values()))
            best = max(pose['people'], key=lambda p: iou(p['box'], stored))
            if iou(best['box'], stored) >= 0.3:
                try:
                    service.select_shooter(token, pose['frame_id'], best['id'])
                    picks += 1
                except Exception:                     # refused (people overlap, no pose): try the next frame, as a user would
                    pass
        pose_only_frames[round(t, 3)] = (service.pose.person_count, pose['selected_box'])
    events = service.stop(token)['feedback']['events']

    def shot_of(event):
        at = event.get('release_seconds') or event['start_seconds']
        near = [(0.0 if start <= at <= end else min(abs(at - start), abs(at - end)), who, uid) for uid, who, start, end, _ in shots]
        near = [n for n in near if n[0] <= 1.5]
        return (min(near)[1], min(near)[2]) if near else (None, None)
    rows = []
    for e in events:
        who, uid = shot_of(e)
        rows.append(dict(event_id=e['event_id'], labelled_player=who, labelled_uid=uid, status=e['status'], scored=e.get('card') is not None,
                         pose_only=bool(e.get('pose_only')), release=e.get('release_seconds'), category=e.get('reason_category'),
                         reason=e.get('pose_reason') or e.get('reason'),
                         people_in_window=sorted({pose_only_frames.get(round(t, 3), (None,))[0] for t in np.arange(round((e.get('release_seconds') or 0) - 1, 2), (e.get('release_seconds') or 0) + 0.31, 1 / 30)} - {None})
                         if e.get('pose_only') else None))
    scored_mine = {r['labelled_uid'] for r in rows if r['scored'] and r['labelled_player'] == player}
    wrong = [r for r in rows if r['status'] == 'associated_estimate' and r['labelled_player'] not in (None, player)]
    return dict(run=name, switch='on' if fallback else 'off', selected=player, removed=removed, picks=picks,
                selected_players_shots=len(mine), scored=len(scored_mine), pose_only_scored=sum(r['scored'] and r['pose_only'] for r in rows),
                pose_only_matches=sum(r['pose_only'] for r in rows), wrong_attributions=len(wrong),
                matched_without_label=sum(r['status'] == 'associated_estimate' and r['labelled_player'] is None for r in rows),
                reasons_for_the_rest={c: sum(1 for r in rows if r['labelled_player'] == player and not r['scored'] and r['category'] == c)
                                      for c in sorted({r['category'] for r in rows if r['labelled_player'] == player and not r['scored'] and r['category']})},
                events=rows)


def replay(args):
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    with open(OUT / 'recording.pkl', 'rb') as f:
        recording = pickle.load(f)
    results = []
    for name in RUNS:
        for fallback in (False, True):
            row = replay_one(args, name, fallback, recording)
            results.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'events'}), flush=True)
            (OUT / 'replays.json').write_text(json.dumps(results, indent=1, default=str) + '\n', encoding='utf-8')
    RESULTS.write_text(json.dumps(dict(clip=CLIP, profile_clip=PROFILE_CLIP, frames=len(recording), runs=results), indent=1, default=str) + '\n',
                       encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['record', 'replay'])
    parser.add_argument('--videos', default=str(ROOT / 'videos'))
    args = parser.parse_args()
    {'record': record, 'replay': replay}[args.command](args)


if __name__ == '__main__':
    main()
