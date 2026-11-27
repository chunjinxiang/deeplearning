"""Complete offline observations, unchanged outcome/pose/court implementations.

Every source frame is detected. The frozen outcome runtime consumes the closest
real observation per 30 Hz training bin; empty bins remain missing. Pose and court
keep all decoded timestamps. Final associations use disk evidence, after proposal
replacement and EOF finalisation, rather than live rolling-cache decisions.
"""
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import subprocess
import numpy as np
from .storage import ROOT, read, write, sha
from .media import frames

LABELS = {'gru': 'Combined GRU', 'cnn': 'Trajectory 1D CNN'}


def source_revision():
    """A portable release has no Git checkout; retain explicit package provenance."""
    release = ROOT / 'release_info.json'
    if release.is_file():
        info = read(release)
        manifest = ROOT / 'bundle_manifest.json'
        return dict(git_commit=info.get('source_commit'),
                    source_worktree_dirty=info.get('source_worktree_dirty'),
                    package_name=info.get('name'),
                    package_manifest_sha256=sha(manifest) if manifest.is_file() else None)
    if (ROOT / '.git').exists():
        try:
            commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                             text=True, stderr=subprocess.DEVNULL).strip()
            return dict(git_commit=commit)
        except (OSError, subprocess.CalledProcessError):
            pass
    return dict(git_commit=None, source_state='source copy without Git or release metadata')


def asset_metadata():
    files = [p for p in (ROOT / 'live-demo/assets').rglob('*') if p.is_file() and p.suffix in {'.pt', '.pth', '.json', '.py'}]
    files += [ROOT / '.cache/models/yolo11m-pose.pt']
    files += [ROOT / name for name in read(ROOT / 'app/live/form_assets.json')]
    versions = {}
    for name in ('av', 'torch', 'ultralytics', 'numpy', 'scikit-learn', 'opencv-python'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    code = [*Path(__file__).parent.glob('*.py'), *(ROOT / 'app/live').glob('*.py')]
    code += [ROOT / p for p in ('live-demo/engine.py', 'courtvision/live_recovery.py',
                               'courtvision/trajectory_classifier.py', 'courtvision/trajectory_cnn.py',
                               'courtvision/pose/live.py', 'courtvision/pose/preprocess.py')]
    return dict(sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in files if p.is_file()},
                code_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in code},
                versions=versions, **source_revision(),
                outcome_sampling='nearest observed source frame per 30 Hz bin; no synthetic observations',
                pose_preprocessing='existing shot_window: 48 samples, -1.0/+0.3s, handedness normalisation',
                tracking='unchanged integrated recovery, selected-person association and guarded court backend')


class TrainingGrid:
    """Use actual PTS, not arrival speed or average source FPS. No duplication."""
    def __init__(self, emit):
        self.emit = emit
        self.pending = None

    def add(self, seconds, detections):
        tick = round(seconds * 30)
        row = (tick, abs(seconds - tick / 30), detections)
        if self.pending is not None and tick != self.pending[0]:
            self.flush()
        if self.pending is None or row[1] < self.pending[1]:
            self.pending = row

    def flush(self):
        if self.pending is not None:
            tick, _, detections = self.pending
            self.emit(detections, tick / 30)
            self.pending = None


def run_analysis(store, folder, progress, check, loader=None):
    from app.live.service import DashboardLiveService
    from app.live.pose import FrozenPoseDetector, SelectedPersonPreview, overlap
    from app.live.form import FrozenFormRuntime, sequence_for_event, SCORERS, DEFAULT_SCORER, required_assets, POSE_ONLY_RULE, POSE_ONLY_LABEL
    from app.live.court import LiveCourt, locate_shot
    from app.live.regions import ShootingRegions
    from app.recorded.pose_overlay import EDGES
    from .profiles import load_compatible, assessment_allowed

    manifest = read(folder / 'manifest.json')
    settings = manifest['settings']
    upload = store.path('uploads', manifest['upload_id'])
    source = read(upload / 'manifest.json')
    media = source['media']
    if sha(upload / source['source_file']) != source['source_sha256']:
        raise ValueError('The original upload changed. Upload the original again.')
    progress(stage='Loading frozen models', fraction=0)
    check()
    service = DashboardLiveService(manifest['device'])
    try:
        models, factory = (loader or service._load)()
    except Exception as exc:
        raise ValueError('Outcome models could not load. Restore live-demo/assets and install requirements/requirements-upload.txt. '
                         'For accelerator errors try --device cpu. Detail: ' + str(exc)) from exc
    session = factory(models, media['width'], settings['model'])
    pose_error = None
    pose_detector = form = scorer = profile = None
    needed = settings['pose_enabled'] or settings['court_enabled']
    if needed:
        try:
            pose_detector = FrozenPoseDetector(service.device)
            pose_detector.imgsz = 1280
        except Exception as exc:
            pose_error = 'Frozen pose extractor unavailable: ' + str(exc)
    if settings['pose_enabled']:
        try:
            form = FrozenFormRuntime(service.device, settings.get('scorer') or DEFAULT_SCORER)
            if settings.get('profile_id'):
                profile, references = load_compatible(store, settings, source['source_sha256'])
                scorer = form.build(references)
        except Exception as exc:
            pose_error = (pose_error + '; ' if pose_error else '') + 'Reference feedback unavailable: ' + str(exc)
    # An uploaded video has no one to re-select a shooter who leaves the frame: re-select them by shirt colour when unambiguous.
    pose = SelectedPersonPreview(pose_detector, needed, None if pose_detector else pose_error, reacquire=True)
    court = LiveCourt(settings['court_enabled'])
    regions = ShootingRegions(True)
    regions.frame_id, regions.shape = settings['setup_frame'], (media['height'], media['width'])
    regions.configure(dict(frame_id=settings['setup_frame'], confirmed=True,
                           basket=settings['basket'], shooting=settings['shooting']))
    provenance = asset_metadata()
    provenance['device'] = service.device
    provenance['reference_profile'] = profile
    scorer_key = settings.get('scorer') or DEFAULT_SCORER
    provenance['pose_scorer'] = dict(id=scorer_key, label=SCORERS[scorer_key], frozen_sha256=required_assets(scorer_key),
                                     pose_model='stock yolo11m-pose at 1280 px') if settings['pose_enabled'] else None
    fallback = bool(settings.get('pose_only_fallback'))          # optional one-person fallback, off by default
    if fallback:
        provenance['pose_only_fallback'] = dict(enabled=True, label=POSE_ONLY_LABEL, rule=POSE_ONLY_RULE)
    write(folder / 'provenance.json', provenance)
    evidence = sqlite3.connect(folder / 'evidence.sqlite')
    evidence.execute('CREATE TABLE frames (frame INTEGER PRIMARY KEY, time REAL UNIQUE, evidence TEXT)')
    evidence.execute('CREATE INDEX times ON frames(time)')
    grid = TrainingGrid(session.update_detections)
    last = None
    try:
        for row in frames(upload / source['source_file']):
            check()
            image, seconds, index = row['image'], row['seconds'], row['index']
            detections = regions.filter(models.detector.predict(image), seconds)
            grid.add(seconds, detections)
            boxes = [[d.label, *map(float, d.xyxy)] for d in detections]
            pose.update(image, seconds, boxes)
            if needed and index == settings['setup_frame'] and pose_detector:
                ranked = sorted([(overlap(settings['shooter_box'], p['box']), p['id']) for p in pose.people], reverse=True)
                if ranked and ranked[0][0] >= .5 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .15):
                    try:
                        pose.select(pose.frame_id, ranked[0][1])
                    except ValueError as exc:
                        pose_error = str(exc)
                else:
                    pose_error = 'Selected rectangle could not uniquely match a detected player; choose a clearer setup frame and rerun.'
            court.record(image, seconds, pose, detections)
            if settings['court_enabled'] and index == settings['setup_frame']:
                draft = court.preview(pose.frame_id, settings['corners'])
                court.confirm(draft['preview_id'], True)
            saved = dict(frame=index, time=seconds, selection=pose.selection_id if pose.selected is not None else None,
                         raw=pose.raw_keypoints, box=pose.selected, boxes=boxes,
                         detections=[dict(label=d.label, confidence=float(d.confidence), xyxy=list(map(float,d.xyxy))) for d in detections],
                         result=court.result if court.result is not None and not court.error else
                                dict(registration=dict(valid=False), calibration_id=None, players=[]),
                         pose_status=pose.error or pose.status, court_error=court.error)
            if fallback:
                saved['people'] = pose.person_count
            evidence.execute('INSERT INTO frames VALUES (?, ?, ?)', (index, seconds, json.dumps(saved, allow_nan=False)))
            # LiveCourt's short history is not the source of final offline matches.
            court.history.clear()
            if index % 30 == 0:
                evidence.commit()
                progress(stage='Analysing original frames', frames=index + 1, seconds=seconds,
                         fraction=.9 * (index + 1) / media['frame_count'])
            last = row
        if last is None or last['index'] + 1 != media['frame_count']:
            raise ValueError('Decoded frame count changed since upload preparation.')
        grid.flush()
        final = session.finish()
        evidence.commit()
        progress(stage='Finalising complete observations', frames=media['frame_count'], seconds=last['seconds'], fraction=.9)
        write(folder / 'events.json', session.recovery.events)
        records, windows = [], {}
        raw_by_id = {e['event_id']: e for e in session.recovery.events}
        for number, event in enumerate(final['events'], 1):
            check()
            progress(stage='Associating final attempts', fraction=.9 + .09 * number / max(len(final['events']), 1))
            raw_event = raw_by_id[event['id']]
            start = max(0, event['start_seconds'] - 2)
            end = min(media['duration'], max(event['end_seconds'], raw_event['emitted_tick'] / 30) + 1)
            rows = [json.loads(r[0]) for r in evidence.execute('SELECT evidence FROM frames WHERE time BETWEEN ? AND ? ORDER BY time', (start, end))]
            association = dict(status='unmatched', reason=pose_error or 'Pose and court matching disabled.', window=None)
            if needed and pose_detector:
                association = sequence_for_event(rows, event, raw_event.get('positions', []), settings['hand'], fallback=fallback)
            window = association.pop('window')
            sid = f"{manifest['id']}_{event['id']:05d}"
            at = association.get('release_seconds')
            matched = association['status'] == 'associated_estimate'
            card, reason = None, pose_error or association.get('pose_reason') or association['reason']
            eligible = bool(settings['pose_enabled'] and window is not None and form is not None and not settings.get('profile_id') and event['ending_complete'] and not association.get('pose_only'))
            if eligible:
                windows[sid] = window
                reason = 'Review this usable enrolment candidate; reference shots are not assessed against themselves.'
            if settings['pose_enabled'] and window is not None and scorer is not None:
                if assessment_allowed(profile, source['source_sha256'], at):
                    try:
                        card = scorer.score(window)
                        card.pop('map', None)
                        card = json.loads(json.dumps(card, allow_nan=False))
                        reason = ''
                    except Exception as exc:
                        reason = 'Frozen form score unavailable: ' + str(exc)
                else:
                    reason = 'Enrolment/earlier action excluded. Assess later, disjoint shots only.'
            if not settings['pose_enabled']:
                reason = 'Pose feedback disabled.'
            location = dict(status='unmapped', xy=None, reason='Court mapping disabled (room mode).')
            if settings['court_enabled']:
                location = locate_shot([r for r in rows if r['result'] is not None], association)
            outcome = event['predicted'] if event['ending_complete'] else 'unknown'
            outcome_reason = event['reason']
            if not event['ending_complete']:
                # A bounded candidate can lack context even in a continuing video.
                outcome_reason = ('incomplete_recording_end' if event.get('terminal', False)
                                  else 'insufficient_ending_context')
            release_frame = next((r['frame'] for r in rows if r['time'] == at), None)
            location.update(coordinate_system='local_paint_unit_v1', units='unitless', physical_dimensions_verified=False)
            if location['xy'] is not None:
                location['status'] = 'mapped_extrapolated' if location['extrapolated'] else 'mapped'
            records.append(dict(shot_id=sid, source_sha256=source['source_sha256'],
                shooting=dict(outcome=outcome, model=LABELS[settings['model']], reason=outcome_reason,
                              attempt_start_seconds=event['start_seconds'], attempt_end_seconds=event['end_seconds'],
                              ending_complete=event['ending_complete'], probabilities_calibrated=False),
                shooter=dict(status=association['status'], player=settings.get('player', 'Selected shooter') if matched else None,
                             track_id=location.get('track_id'), release_frame=release_frame,
                             identity_basis='selected_person_pose_only' if association.get('pose_only') else 'selected_person_ball_release',
                             **({'label': POSE_ONLY_LABEL} if association.get('pose_only') else {}),
                             reason=association['reason']),
                pose=dict(status='scored' if card else 'unavailable', model='Frozen ' + SCORERS[scorer_key],
                          scorer=scorer_key, scorer_label=SCORERS[scorer_key],
                          consistency_score=card['score'] if card else None, feedback=card['sentence'] if card else '',
                          phases=card['phases'] if card else {}, largest_joint_difference=card.get('top') if card else None,
                          reason=reason, eligible_reference=eligible, profile_id=settings.get('profile_id'),
                          **({'pose_only': True, 'label': POSE_ONLY_LABEL} if association.get('pose_only') else {})),
                court=location, playback=dict(start_seconds=start, end_seconds=end, release_seconds=at,
                                              decision_seconds=min(media['duration'], raw_event['emitted_tick'] / 30)),
                association=association))
            overlay = []
            if matched:
                for i, r in enumerate(rows):
                    if r['selection'] != association['selection_id'] or r['raw'] is None:
                        continue
                    joints = [[x / media['width'], y / media['height'], c] if c >= .5 and 0 <= x <= media['width'] and 0 <= y <= media['height'] else None for x, y, c in r['raw']]
                    next_time = rows[i + 1]['time'] if i + 1 < len(rows) else min(end, r['time'] + .05)
                    overlay.append(dict(frame=r['frame'], time=r['time'], end_time=min(next_time, r['time'] + .2), joints=joints))
            write(folder / (sid + '.pose.json'), dict(shot_id=sid, status='available' if overlay else 'unavailable',
                  reason=association['reason'], frames=overlay, edges=EDGES, source_size=[media['width'], media['height']],
                  fps=media['fps'], timestamp_basis='source_pts'))
        if windows:
            np.savez_compressed(folder / 'reference_candidates.npz', **windows)
        result = dict(schema_version='courtvision.upload.v1', run_id=manifest['id'], source_name=source['name'],
                      source_sha256=source['source_sha256'], fps=media['fps'], records=records,
                      observations=dict(decoded_frames=media['frame_count'], last_source_seconds=last['seconds']),
                      model_label=LABELS[settings['model']], settings=settings,
                      summary=dict(shooters_matched=sum(r['shooter']['status'] == 'associated_estimate' for r in records),
                                   pose_feedback_available=sum(r['pose']['consistency_score'] is not None for r in records),
                                   court_locations_available=sum(r['court']['xy'] is not None for r in records)),
                      limitations=['Consistency measures similarity to reference motion, not correct technique or scoring probability.',
                                   'Court coordinates are unitless paint estimates; no measured distances or two/three-point claims.',
                                   'Uncertain identities, incomplete endings and unsupported ground positions are withheld.',
                                   'Selection loss is permanent for this run. Choose a later clear setup frame in a new run to reassess later actions.',
                                   'The playback copy is silent; inference uses the original video frames.'],
                      media_available=True, media_url=f"/api/uploads/{manifest['upload_id']}/media", provenance=provenance)
        write(folder / 'results.json', result)
        artifacts = [p for p in folder.iterdir() if p.name in {'results.json', 'provenance.json', 'events.json', 'reference_candidates.npz'} or p.name.endswith('.pose.json')]
        write(folder / 'checksums.json', {p.name:sha(p) for p in artifacts})
        return result
    finally:
        evidence.close()
