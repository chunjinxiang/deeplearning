"""The full reference flow on old own footage (docs/data/live_select_v1), through the dashboard service with the real models:
usable attempts -> Stop -> review/select 10-20 -> save -> reload in a new session -> later shots scored. Profiles go to a temporary
store (never outputs/live_form_profiles_v1); sample_navy_v1 is not touched.

Session 1 enrols on one clip with the shooter selected (and picked again before each labelled shot if the selection was dropped, as a user
would). Session 2 loads the saved profile and scores the same player's shots on another clip. Old own adaptation footage only.
Usage: python scripts/validate_live_enrolment.py --out outputs/live_select_v1/flow.json
"""
from pathlib import Path
import argparse
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

FRAME = (1280, 720)
ENROL = (('videos/practice_session_02_camera_a_first_180s_cfr30.mp4', 'videos/practice_session_02_camera_a_training_180_360_cfr30.mp4'), 'red')   # one session, 0-360 s
SCORE = ('videos/practice_session_01_camera_a_training_360_540_cfr30.mp4', 'red')


def replay(service, token, clip, player, iou, shots, offset=0.0):
    """Sends a clip's frames (stream time from ``offset``); selects the player before each of their labelled shots when not selected.
    Returns the number of picks."""
    capture, index, picks = cv2.VideoCapture(clip), -1, 0
    rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
    mine = [s for s in shots if s[1] == player]
    while True:
        ok, image = capture.read()
        index += 1
        if not ok:
            break
        t = offset + index / rate
        jpeg = cv2.imencode('.jpg', cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        pose = service.frame(token, t, jpeg)['pose']
        upcoming = next((s for s in mine if s[2] - 2.0 <= t - offset <= s[2]), None)
        if upcoming and pose['selected_box'] is None and pose['people']:
            stored = next(iter(upcoming[4].values()))
            best = max(pose['people'], key=lambda p: iou(p['box'], stored))
            if iou(best['box'], stored) >= 0.3:
                try:
                    service.select_shooter(token, pose['frame_id'], best['id'])
                    picks += 1
                except Exception:
                    pass
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu-cap-gb', type=float, default=13.0)
    args = parser.parse_args()
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_cap_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from app.live.form import ReferenceStore
    from app.live.service import DashboardLiveService
    from courtvision.pose.live_assoc import iou
    sys.path.insert(0, str(ROOT / 'scripts'))
    from validate_live_selection import labelled_shots
    store = ReferenceStore(tempfile.mkdtemp())
    service = DashboardLiveService('cuda' if torch.cuda.is_available() else 'cpu', reference_store=store)
    report = {}
    # Session 1: enrolment.
    clips, player = ENROL
    token = service.start('gru', pose_enabled=True, form_options={'enabled': True, 'name': 'Red (old own footage)', 'hand': 'right', 'source': 'camera'})['token']
    picks = 0
    for number, clip in enumerate(clips):
        picks += replay(service, token, clip, player, iou, labelled_shots(clip, FRAME[0] / 3840), offset=180.0 * number)
    final = service.stop(token)
    clip = ' + '.join(Path(c).name for c in clips)
    events = final['feedback']['events']
    usable = [e['event_id'] for e in events if e['eligible_reference']]
    report['enrol'] = dict(clip=clip, picks=picks, shot_events=len(events), usable=len(usable),
                           categories={c: sum(e.get('reason_category') == c for e in events) for c in sorted({e.get('reason_category') for e in events if e.get('reason_category')})})
    if len(usable) < 10:
        report['result'] = f'only {len(usable)} usable shots: fewer than the 10 a profile needs'
    else:
        chosen, last = [], None
        for event in sorted((e for e in events if e['eligible_reference']), key=lambda e: e['release_seconds']):
            if last is None or event['release_seconds'] - last >= 1.3:              # the store refuses overlapping actions
                chosen.append(event['event_id'])
                last = event['release_seconds']
        info = service.save_reference_profile(token, chosen[:20])
        report['saved'] = dict(references=info['count'], sample_only=info['sample_only'], profile=info['id'])
        # Session 2: reload the profile and score later shots.
        clip, player = SCORE
        token = service.start('gru', pose_enabled=True, form_options={'enabled': True, 'name': 'Red (old own footage)', 'hand': 'right', 'source': 'camera',
                                                                      'profile_id': info['id']})['token']
        picks = replay(service, token, clip, player, iou, labelled_shots(clip, FRAME[0] / 3840))
        events = service.stop(token)['feedback']['events']
        cards = [e['card']['score'] for e in events if e.get('card')]
        report['score'] = dict(clip=Path(clip).name, picks=picks, shot_events=len(events), scored=len(cards),
                               scores=[round(c, 1) for c in cards])
        report['result'] = 'flow completed' if cards else 'profile saved and reloaded, but no later shot was scored'
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
