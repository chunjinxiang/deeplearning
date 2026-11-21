"""Shooting parity: the selection change must not alter what the shooting pipeline sees or says. The same detections go through the
dashboard service with the pose preview off, with the base selection code (app/live/pose.py at the base commit, read from git), and with
this branch's code, with a shooter selected and duplicate boxes present. Every shooting field of every frame response, and the final view
after Stop, must be byte-identical: ball and player boxes, events, counts and predictions."""
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.live import service as service_module
from app.live.service import DashboardLiveService
from courtvision.core import Detection
from test_dashboard_live import ROOT, LiveSession, fixture
from test_pose_live_assoc import person

BASE_COMMIT = 'f83c394'                        # feature/live-pose-court when this branch started
POSE_KEYS = ('pose', 'feedback', 'court', 'regions')


def scripted_detections(frames=120):
    """Per frame: the shooter's box (with the nested duplicate on two frames in three), a second player, and a ball rising from the hand."""
    out = []
    for i in range(frames):
        box, _ = person(400, 400)
        found = [Detection('player', .9, tuple(box.tolist())), Detection('player', .8, (700.0, 250.0, 820.0, 560.0))]
        if i % 3:
            found.append(Detection('player', .6, (box[0] + 8, box[1] + 105, box[2] - 10, box[3] + 2)))
        if 30 <= i < 70:
            found.append(Detection('ball', .7, (440.0, 330.0 - 6 * (i - 30), 470.0, 360.0 - 6 * (i - 30))))
        out.append(found)
    return out


def base_preview_class():
    source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:app/live/pose.py'], capture_output=True, text=True)
    if source.returncode:
        return None
    path = Path(tempfile.mkdtemp()) / 'base_pose.py'
    path.write_text(source.stdout, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('base_pose', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SelectedPersonPreview


class ShootingParity(unittest.TestCase):
    def run_session(self, pose, preview_class=None):
        detections, calls = scripted_detections(), {'n': 0}
        models = fixture()

        def predict(image):
            calls['n'] += 1
            return detections[calls['n'] - 1]
        models.detector = SimpleNamespace(predict=predict)
        skeleton = person(400, 400)
        poses = SimpleNamespace(predict=lambda image: [{'box': skeleton[0].tolist(), 'keypoints': skeleton[1].tolist()}], imgsz=640)
        service = DashboardLiveService('cpu', loader=lambda: (models, LiveSession), pose_loader=lambda device: poses)
        original = service_module.SelectedPersonPreview
        if preview_class is not None:
            service_module.SelectedPersonPreview = preview_class
        try:
            token = service.start('gru', pose_enabled=pose)['token']
            jpeg = cv2.imencode('.jpg', np.full((720, 1280, 3), 90, np.uint8))[1].tobytes()
            shooting, kept, merged = [], 0, 0
            for i in range(len(detections)):
                view = service.frame(token, i / 30, jpeg)
                if pose and i == 0:
                    shooter = next(p['id'] for p in view['pose']['people'] if p['box'][0] < 500)
                    service.select_shooter(token, view['pose']['frame_id'], shooter)
                shooting.append({k: v for k, v in view.items() if k not in POSE_KEYS})
                kept += view['pose']['selected_box'] is not None
                merged += bool(view['pose'].get('merged_duplicates'))
            final = service.stop(token)
            shooting.append({k: v for k, v in final.items() if k not in POSE_KEYS})
        finally:
            service_module.SelectedPersonPreview = original
        return json.dumps(shooting, sort_keys=True, default=str).encode(), (kept, merged)

    def test_shooting_outputs_are_byte_identical_with_pose_off_base_and_new(self):
        off, _ = self.run_session(False)
        new, (kept, merged) = self.run_session(True)
        self.assertEqual(off, new)
        self.assertIn(b'ball', off)
        self.assertGreaterEqual(kept, 115)                       # the shooter stays selected through the duplicate boxes ...
        self.assertGreater(merged, 50)                           # ... which were merged by pose evidence
        base_class = base_preview_class()
        if base_class is None:
            self.skipTest('git or the base commit is not available')
        base, (base_kept, _) = self.run_session(True, base_class)
        self.assertEqual(off, base)
        self.assertLess(base_kept, 5)                            # the base code drops the selection at the first duplicate


if __name__ == '__main__':
    unittest.main()
