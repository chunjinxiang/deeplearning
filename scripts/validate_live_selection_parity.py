"""Shooting parity on real footage (docs/data/live_select_v1): the real shooting detector's detections of an old own clip are recorded once,
then the same detections go through the dashboard service three times: pose off, the base selection code (f83c394) with the shooter
selected, and this branch with the shooter selected (the frozen pose model runs for real). Every shooting field of every frame response and
the final view after Stop (ball and player boxes, events, counts, predictions) must be byte-identical.
Usage: python scripts/validate_live_selection_parity.py [--seconds 60] --out outputs/live_select_v1/parity.json
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import cv2  # noqa: E402

CLIP, SHOT = 'videos/practice_session_02_camera_a_first_180s_cfr30.mp4', 'trajectory_training_batch_v2_001'
POSE_KEYS = ('pose', 'feedback', 'court', 'regions')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, 13 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from app.live import service as service_module
    from courtvision.pose.live_assoc import iou
    from validate_live_selection import base_modules, labelled_shots
    base_preview, base_form = base_modules()
    new_preview, new_form = service_module.SelectedPersonPreview, service_module.LiveFormFeedback
    capture, frames = cv2.VideoCapture(CLIP), []
    while len(frames) < args.seconds * 30:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.imencode('.jpg', cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    stored = next(s for s in labelled_shots(CLIP, 1280 / 3840) if s[0] == SHOT)[4]
    first_box = next(iter(stored.values()))
    cache = []
    runs, selected = {}, {}
    for name, pose_on, classes in (('base', True, (base_preview, base_form)), ('new', True, (new_preview, new_form)), ('pose_off', False, (new_preview, new_form))):
        service_module.SelectedPersonPreview, service_module.LiveFormFeedback = classes
        service = service_module.DashboardLiveService('cuda')
        models, session_factory = service._load()
        service.models, service.session_factory = models, session_factory       # start() then uses these models, with the wrapper
        real = models.detector.predict if not cache else None
        calls = {'n': 0}

        def predict(image, real=real, calls=calls):
            calls['n'] += 1
            if real is not None:
                cache.append(real(image))
            return cache[calls['n'] - 1]
        models.detector.predict = predict
        token = service.start('gru', pose_enabled=pose_on, form_options={'enabled': pose_on, 'name': 'Shooter', 'hand': 'right', 'source': 'camera'})['token']
        shooting, kept = [], 0
        for i, jpeg in enumerate(frames):
            view = service.frame(token, i / 30, jpeg)
            if pose_on and view['pose']['selected_box'] is None and i / 30 >= 1.6 and view['pose']['people']:
                best = max(view['pose']['people'], key=lambda p: iou(p['box'], first_box))
                if iou(best['box'], first_box) >= 0.3:
                    try:
                        service.select_shooter(token, view['pose']['frame_id'], best['id'])
                    except Exception:
                        pass
            kept += pose_on and view['pose']['selected_box'] is not None
            shooting.append({k: v for k, v in view.items() if k not in POSE_KEYS})
        final = service.stop(token)
        shooting.append({k: v for k, v in final.items() if k not in POSE_KEYS})
        runs[name] = json.dumps(shooting, sort_keys=True, default=str).encode()
        selected[name] = kept
        models.detector.predict = real or predict
    service_module.SelectedPersonPreview, service_module.LiveFormFeedback = new_preview, new_form
    digest = {k: hashlib.sha256(v).hexdigest() for k, v in runs.items()}
    report = dict(clip=Path(CLIP).name, frames=len(frames), detections_recorded_once=len(cache), sha256_of_shooting_outputs=digest,
                  identical=len(set(digest.values())) == 1, frames_selected=selected,
                  ball_detections=sum(d.label == 'ball' for frame in cache for d in frame), shot_events=json.loads(runs['new'])[-1].get('counts'))
    Path(args.out).write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    print(json.dumps(report, default=str))
    if not report['identical']:
        sys.exit('Shooting outputs differ.')


if __name__ == '__main__':
    main()
