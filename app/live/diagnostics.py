"""Opt-in local detection journal; never changes tracking or model outputs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
from courtvision.room_inputs import profile_for_model


def serial(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(type(value).__name__)


class LiveDiagnostics:
    def __init__(self, folder, root, model, device, config, room_recovery=False):
        self.file = None
        self.bytes_written = 0
        self.path = None
        self.last_pose_state = None
        try:
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
            self.path = folder / (name + '.jsonl')
            self.file = self.path.open('x', encoding='utf-8')
            assets = Path(root) / 'live-demo/assets'
            paths = [assets/'best_custom_v2.pt', assets/'combined/sampling.py',
                     Path(root)/'live-demo/engine.py', Path(root)/'courtvision/live_recovery.py',
                     Path(root)/'courtvision/room_tracking.py', Path(root)/'courtvision/room_inputs.py',
                     Path(root)/'courtvision/core.py', Path(root)/'courtvision/practice_candidate.py']
            for part in ('combined', 'cnn'):
                paths += list((assets/part).glob('*.pt')) + list((assets/part).glob('*.json'))
            hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in paths if p.is_file()}
            self.write(dict(kind='start', schema=1, model=model, device=device, config=config,
                            sha256=hashes, time_grid_fps=30, room_recovery=room_recovery,
                            room_input_profile=profile_for_model(model) if room_recovery else None,
                            note='Detector outputs, not raw video. No image, audio, name or session token stored.'))
            print('Live diagnostic log: ' + str(self.path), flush=True)
        except Exception as error:
            self.fail(error)

    def fail(self, error):
        print('Diagnostic logging stopped; shooting continues: ' + str(error), flush=True)
        self.close()

    def write(self, row):
        if self.file is None:
            return
        try:
            line = json.dumps(row, default=serial, allow_nan=False, separators=(',', ':')) + '\n'
            self.bytes_written += len(line.encode('utf-8'))
            if self.bytes_written > 100_000_000:
                raise OSError('100 MB log limit reached; start a new session for another log.')
            self.file.write(line)
            self.file.flush()
        except Exception as error:
            self.fail(error)

    def frame(self, seconds, shape, raw, accepted, view, regions):
        def pack(items):
            return [dict(label=d.label, confidence=d.confidence, xyxy=d.xyxy) for d in items]
        self.write(dict(kind='frame', seconds=seconds, shape=list(shape),
                        detections=pack(raw), accepted_detections=pack(accepted),
                        regions=regions, view=view))

    def finish(self, view, reason='stop'):
        self.write(dict(kind='finish', reason=reason, view=view))
        self.close()

    def pose_state(self, seconds, pose, feedback):
        """Log readiness changes, never player names, images or joint coordinates."""
        if not pose.get('enabled') and not feedback.get('enabled'):
            return
        state = dict(available=bool(pose.get('available')), selected=bool(pose.get('selected_box')),
                     visible_joints=sum(bool(p and len(p)==3 and p[2]>=.5) for p in pose.get('keypoints',[])),
                     feedback_enabled=bool(feedback.get('enabled')),
                     usable_references=int(feedback.get('usable_references',0)),
                     tracking=pose.get('tracking'),merged_duplicates=int(pose.get('merged_duplicates',0)),
                     unclear_overlaps=int(pose.get('unclear_overlaps',0)),
                     events=[{key:r.get(key) for key in ('event_id','status','eligible_reference','reason_category')}
                             for r in feedback.get('events',[])])
        if state != self.last_pose_state:
            self.write(dict(kind='pose_state',seconds=seconds,**state))
            self.last_pose_state=state

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
            self.file = None
