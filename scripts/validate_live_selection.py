"""Live shooter selection on real footage (docs/data/live_select_v1): a clip through the dashboard service with the real shooting models
and the frozen pose model, frame by frame as the browser sends them (1280x720 JPEG), with the base selection code (f83c394) or this
branch, at the clip's frame rate or about 10 fps. Reference enrolment is on (pose at 1280 px), as in the failing demo.

The shooter is selected by the harness (the user does this in the app): the person overlapping a labelled shot's stored shooter box
(``--select-shot``, old own footage, 2 s before that shot) or the person under a point at a time (``--select-at T X Y``, any clip). With
``--reselect`` (labelled footage), a dropped selection is picked again 2 s before each later labelled shot of the same player, as a user
who sees "Select the shooter again" would; the number of picks shows how often that was needed.

Counted per run:
- frames with the selection kept, losses and their messages;
- wrong switches: with labels, a selected box on another labelled shooter, or off the selected player's own stored box during their
  shots. Without labels, frames whose torso colour departs from the first selection are flagged and saved as a contact sheet to check by
  eye (local only, never committed);
- the shot events, which are matched to the selected shooter, and how many give a usable (complete) pose window, with the reason
  categories of the rest.

Old own footage only: the adaptation clips, never the 6 Nov session, the online videos, the test/holdout clips or the reserved own clips.
Usage: python scripts/validate_live_selection.py --clip videos/<clip> --code new|base --fps 30|10 [--select-shot UID | --select-at T X Y]
       [--seconds 180] [--hand right] --out outputs/live_select_v1/<run>.json
"""
from pathlib import Path
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BASE_COMMIT = 'f83c394'
FRAME = (1280, 720)
RESERVED = ('_test_', '_holdout_', 'session_20261106', '/online/', 'IMG_')


def base_modules():
    """The base commit's SelectedPersonPreview and LiveFormFeedback (its form.py imports app.live.matching, unchanged)."""
    folder, out = Path(tempfile.mkdtemp()), {}
    for name, path in (('pose', 'app/live/pose.py'), ('form', 'app/live/form.py')):
        source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:{path}'], capture_output=True, text=True, check=True).stdout
        (folder / f'base_{name}.py').write_text(source, encoding='utf-8')
        spec = importlib.util.spec_from_file_location(f'app.live.base_{name}', folder / f'base_{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        out[name] = module
    return out['pose'].SelectedPersonPreview, out['form'].LiveFormFeedback


def labelled_shots(clip, scale):
    """[(uid, player, start s, end s, {frame: stored shooter box at FRAME scale})] for an old own clip, or [] for other footage."""
    try:
        from courtvision.pose import datasets, shot_detect
        index = shot_detect.load_shot_index()
    except Exception:
        return []
    out = []
    for row in index[index.video_id == Path(clip).name].itertuples():
        path = datasets.KEYPOINTS / f'{row.shot_uid}.npz'
        if row.player_id not in datasets.KNOWN_HAND or not path.is_file():
            continue
        data = np.load(path)
        boxes = {int(f): b * scale for f, b in zip(data['frame_indices'], data['boxes']) if np.isfinite(b).all()}
        out.append((row.shot_uid, row.player_id, row.start_frame / row.fps, row.end_frame / row.fps, boxes))
    return out


def iou(a, b):
    from courtvision.pose.live_assoc import iou as box_iou
    return box_iou(a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--clip', required=True)
    parser.add_argument('--code', choices=['new', 'base'], default='new')
    parser.add_argument('--fps', type=float, default=30.0, help='frames sent per second: the clip rate, or fewer to mimic slow processing')
    parser.add_argument('--select-shot', default=None, help='old own footage: select the person overlapping this shot\'s stored shooter box')
    parser.add_argument('--select-at', nargs=3, type=float, default=None, metavar=('T', 'X', 'Y'), help='select the person under (x, y) at 1280x720, at time T s')
    parser.add_argument('--seconds', type=float, default=None)
    parser.add_argument('--reselect', action='store_true', help='pick the shooter again before each later labelled shot, if dropped')
    parser.add_argument('--hand', choices=['left', 'right'], default=None)
    parser.add_argument('--gpu-cap-gb', type=float, default=13.0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if any(part in Path(args.clip).as_posix() for part in RESERVED):
        sys.exit('Locked test footage: not used for development checks.')
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_cap_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from app.live import service as service_module
    from app.live.form import ReferenceStore
    from app.pose import engine
    if args.code == 'base':
        service_module.SelectedPersonPreview, service_module.LiveFormFeedback = base_modules()
    capture = cv2.VideoCapture(args.clip)
    rate, size = capture.get(cv2.CAP_PROP_FPS) or 30.0, (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    scale = FRAME[0] / size[0]
    shots = labelled_shots(args.clip, scale)
    target = next((s for s in shots if s[0] == args.select_shot), None) if args.select_shot else None
    player = target[1] if target else None
    hand = args.hand or ('left' if player == 'navy' else 'right')
    service = service_module.DashboardLiveService('cuda' if torch.cuda.is_available() else 'cpu')
    service.reference_store = ReferenceStore(tempfile.mkdtemp())
    token = service.start('gru', pose_enabled=True, form_options={'enabled': True, 'name': 'Shooter', 'hand': hand, 'source': 'camera'})['token']
    step = max(1, round(rate / args.fps))
    select_t = max(0.0, target[2] - 2.0) if target else (args.select_at[0] if args.select_at else 0.0)
    later = [s for s in shots if target and s[1] == player and s[2] > target[2]] if args.reselect else []
    rows, selected_at, signature, flagged, sheet, index, started, picks = [], None, None, [], [], -1, time.perf_counter(), 0
    while True:
        ok, image = capture.read()
        index += 1
        if not ok or (args.seconds and index / rate > args.seconds):
            break
        if index % step:
            continue
        t = index / rate
        small = cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        view = service.frame(token, t, jpeg)
        pose = view['pose']
        upcoming = next((s for s in later if s[2] - 2.0 <= t <= s[2]), None)
        if selected_at is not None and upcoming and pose.get('selected_box') is None:
            target = upcoming                                       # the user picks the shooter again before their next shot
        want = (selected_at is None and t >= select_t) or (upcoming is not None and target is upcoming and pose.get('selected_box') is None)
        if want and pose['people']:
            if target:
                stored = target[4][index] if index in target[4] else next(iter(target[4].values()))
                best = max(pose['people'], key=lambda p: iou(p['box'], stored))
                pick = best if iou(best['box'], stored) >= 0.3 else None
            else:
                x, y = args.select_at[1:] if args.select_at else (FRAME[0] / 2, FRAME[1] / 2)
                inside = [p for p in pose['people'] if p['box'][0] <= x <= p['box'][2] and p['box'][1] <= y <= p['box'][3]]
                pick = min(inside, key=lambda p: (p['box'][2] - p['box'][0]) * (p['box'][3] - p['box'][1])) if inside else None
            if pick is not None:
                try:
                    pose = service.select_shooter(token, pose['frame_id'], pick['id'])
                    selected_at = t if selected_at is None else selected_at
                    picks += 1
                except Exception as error:             # overlap or no pose here: try the next frame, as a user would
                    rows.append(dict(time=t, event='pick refused', reason=str(error)))
        box = pose.get('selected_box')
        wrong = None
        for uid, who, start, end, boxes in shots:
            if box is None or not start <= t <= end or index not in boxes:
                continue
            overlap_shooter = iou(box, boxes[index])
            if who != player and overlap_shooter > 0.5:
                wrong = f'on {who} ({uid})'
            if who == player and overlap_shooter < 0.1:
                wrong = f'off {who} ({uid})'
        colour = None
        if box is not None and pose.get('keypoints') and getattr(service.pose, 'raw_keypoints', None) is not None:
            found = engine.torso_signature(small, np.asarray(service.pose.raw_keypoints, float), np.asarray(box, float))
            if found is not None:
                signature = found if signature is None else signature
                colour = float(engine.colour_distance(signature, found))
                if colour > engine.COLOUR_THRESHOLD and len(sheet) < 24:
                    flagged.append(t)
                    sheet.append(cv2.rectangle(small.copy(), tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), (0, 255, 255), 3))
        rows.append(dict(time=t, selected=box is not None, status=pose.get('status'), tracking=pose.get('tracking'),
                         players=sum(b[0] == 'player' for b in view['boxes']), people=len(pose.get('people', [])),
                         merged=pose.get('merged_duplicates', 0), unclear=pose.get('unclear_overlaps', 0), wrong=wrong, colour=colour))
    final = service.stop(token)
    frames = [r for r in rows if 'selected' in r and selected_at is not None and r['time'] >= selected_at]
    losses = [b for a, b in zip(frames, frames[1:]) if a['selected'] and not b['selected']]
    events = final['feedback']['events']

    def shot_of(event):
        at = event.get('release_seconds') or event['start_seconds']
        near = [(min(abs(at - start), abs(at - end)) if not start <= at <= end else 0.0, who, uid) for uid, who, start, end, _ in shots]
        near = [n for n in near if n[0] <= 1.5]
        return (min(near)[1], min(near)[2]) if near else (None, None)
    report = dict(clip=Path(args.clip).name, code=args.code, fps_sent=round(rate / step, 1), seconds=round(index / rate, 1), hand=hand,
                  selection=dict(selected_at=selected_at, frames_after=len(frames), frames_kept=sum(r['selected'] for r in frames),
                                 losses=len(losses), loss_messages=sorted({r['status'] for r in frames if not r['selected']}),
                                 frames_merged=sum(bool(r['merged']) for r in frames), frames_unclear=sum(bool(r['unclear']) for r in frames),
                                 wrong_switches=sum(bool(r['wrong']) for r in frames), wrong=[r for r in frames if r['wrong']][:10],
                                 colour_flags=len(flagged), colour_flag_times=flagged[:24], picks=picks,
                                 picks_refused=sum(r.get('event') == 'pick refused' for r in rows)),
                  shots=[dict(event_id=e['event_id'], start=e['start_seconds'], labelled_player=shot_of(e)[0], labelled_uid=shot_of(e)[1],
                              status=e['status'], usable_window=bool(e['eligible_reference']), category=e.get('reason_category'),
                              reason=e.get('pose_reason') or e.get('reason')) for e in events],
                  seconds_to_run=round(time.perf_counter() - started, 1),
                  frames=[{k: r[k] for k in ('time', 'selected', 'tracking', 'players', 'merged', 'unclear')} for r in frames])
    mine = [s for s in report['shots'] if player is None or s['labelled_player'] == player]
    report['summary'] = dict(shot_events=len(events), selected_players_shots=len(mine), matched=sum(s['status'] == 'associated_estimate' for s in mine),
                             usable_windows=sum(s['usable_window'] for s in mine),
                             matched_to_other_players=sum(s['status'] == 'associated_estimate' and player is not None and s['labelled_player'] not in (None, player)
                                                          for s in report['shots']),
                             categories={c: sum(s['category'] == c for s in mine) for c in sorted({s['category'] for s in mine if s['category']})})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    if sheet:
        cv2.imwrite(str(out.with_suffix('.flagged.jpg')), np.vstack([np.hstack(sheet[i:i + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[i:i + 4])))
                                                                    for i in range(0, len(sheet), 4)]))
    print(json.dumps(dict(run=out.stem, **report['selection'], **report['summary']), default=str))


if __name__ == '__main__':
    main()
