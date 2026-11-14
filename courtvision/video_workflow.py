"""Full-video scope, prerequisite checks and progress for the notebook.

This orchestration layer does not change tracking, association or scoring rules.
References are prerequisites only for mapping/scoring, never player detection.
Reference coverage is not a guarantee of successful tracking.
"""
from contextlib import contextmanager
from pathlib import Path
import re
import shutil
import threading
import time

from . import shot_chart as chart


def selected_frame_count(video, max_test_frames=None):
    if max_test_frames is not None and (type(max_test_frames) is not int or max_test_frames < 1):
        raise ValueError('MAX_TEST_FRAMES must be a positive integer or None for the whole video.')
    return video.frames if max_test_frames is None else min(video.frames, max_test_frames)


def require_frame_rows(rows, count, label='Observations'):
    if len(rows) != count or any(type(r.get('frame')) is not int or r['frame'] != f
                                 for f, r in enumerate(rows)):
        raise ValueError(f'{label} must cover exactly frames 0-{count-1}; partial or unordered data rejected.')


def require_analysis(analysis, video, count):
    chart.validate_outputs(analysis.shots, analysis.observations, analysis.metadata, video,
        analysis.metadata['hashes']['model'], analysis.metadata['config'], count)


def uncovered_ranges(count, segments):
    """Inclusive uncovered intervals, without constructing a per-frame bitmap."""
    cursor, missing = 0, []
    for start, end in sorted(segments):
        start, end = max(0, start), min(count-1, end)
        if start > end:
            continue
        if start > cursor:
            missing.append([cursor, start-1])
        cursor = max(cursor, end+1)
    if cursor < count:
        missing.append([cursor, count-1])
    return missing


def _check_reference_scope(video, count):
    if type(count) is not int or not 1 <= count <= video.frames:
        raise ValueError('Reference checks require a frame range within the selected video.')


def _court_references(root, video, calibrations=None):
    from . import camera_alignment as camera
    if calibrations is None:
        return camera.geometry_checked_calibrations(root, video)
    calibrations = list(calibrations)
    # Validate the actual notebook inputs, including pending unsaved candidates.
    # Discovering other saved anchors must not silently approve these instead.
    for cal in calibrations:
        camera.validate_for_video(cal, video)
        if cal.metadata.get('geometry_reviewed') is not True or not camera.geometry_report(cal)['passed']:
            raise ValueError('Court anchor needs reviewed, passing independent geometry checks in Q7-Q8.')
    return list(calibrations), []


def _hoop_references(root, video, paths=None):
    from . import basic_detector as basic
    if paths is None:
        paths = [p for _,p in basic.discover_hoops(root,video)]
    return [basic.load_hoop_reference(chart.project_path(root,p),video) for p in paths]


def require_court_references(root, video, count, *, calibrations=None):
    """Q9/Q10 prerequisite: reviewed court geometry only; hoops are irrelevant."""
    _check_reference_scope(video, count)
    try:
        accepted, _ = _court_references(root, video, calibrations)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError(f'Q9-Q10 court setup required: {exc} Review the selected anchors in Q7-Q8.') from exc
    missing = uncovered_ranges(count, [(c.metadata['start_frame'],c.metadata['end_frame']) for c in accepted])
    if missing:
        raise ValueError(f'Q9-Q10 court setup required for frames 0-{count-1}. Court gaps: {missing}. '
                         'Create/review court anchors in Q7-Q8, then rerun Q9-Q10. '
                         'Q4-Q5 player detection, identities and pixel foot positions can run without references.')
    return dict(ready=True, court_anchors=len(accepted), court_missing_ranges=missing)


def require_hoop_references(root, video, count, *, paths=None):
    """Q11 Basic prerequisite: the original strict hoop selection, without court checks."""
    from . import basic_detector as basic
    _check_reference_scope(video, count)
    try:
        return basic.select_hoop_references(root, video, count, paths=paths)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError(f'Q11 Basic shot analysis hoop setup required: {exc} '
                         'Create/review rim and support-template references in Q7-Q8, then rerun Q11. '
                         'Court calibration is not required for shot detection/scoring.') from exc


def require_alignments(alignments, count, calibrations):
    """Require Q9 coverage/provenance while retaining its explicitly invalid frames."""
    if set(alignments) != set(range(count)):
        raise ValueError('Run Q9 for every selected frame before Q10 player mapping.')
    by_id = {c.identifier:c for c in calibrations}
    for frame, row in alignments.items():
        if row.get('valid'):
            cal = by_id.get(row.get('calibration_id'))
            if cal is None or not cal.metadata['start_frame'] <= frame <= cal.metadata['end_frame']:
                raise ValueError('Alignment refers to different court anchors or bounds. Rerun Q9 before Q10.')


def reference_readiness(root, video, count, *, detector_mode='basic_demo', hoop_paths=None, strict=True):
    """Advisory per-stage readiness; strict=False reports invalid references without blocking Q4."""
    _check_reference_scope(video, count)
    if detector_mode not in {'basic_demo', 'custom'}:
        raise ValueError('Choose basic_demo or custom detection.')
    errors = dict(court_reference_error=None, hoop_reference_error=None)
    try:
        calibrations, excluded = _court_references(root, video)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        if strict:
            raise
        calibrations, excluded = [], []
        errors['court_reference_error'] = str(exc)
    court_missing = uncovered_ranges(count, [(c.metadata['start_frame'],c.metadata['end_frame'])
                                             for c in calibrations])
    references = []
    if detector_mode == 'basic_demo':
        try:
            references = _hoop_references(root, video, hoop_paths)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            if strict:
                raise
            errors['hoop_reference_error'] = str(exc)
    hoop_missing = uncovered_ranges(count, [(r['start_frame'],r['end_frame']) for r in references]) \
        if detector_mode == 'basic_demo' else []
    return dict(video_sha256=video.sha256, selected_frames=count, selected_range=[0,count-1],
        detector_mode=detector_mode, court_anchors=len(calibrations), hoop_references=len(references),
        court_missing_ranges=court_missing, hoop_missing_ranges=hoop_missing,
        ready=not court_missing and not hoop_missing,
        player_detection_ready=True, court_ready=not court_missing, hoop_ready=not hoop_missing,
        **errors,
        excluded_court_references=len(excluded),
        automatic_court_initialization=False,
        automatic_hoop_initialization='checkpoint_dependent' if detector_mode=='custom' else False,
        note='Coverage does not certify tracking. Cuts, drift or lost templates can still require new reviewed anchors.')


def require_references(root, video, count, **options):
    report = reference_readiness(root,video,count,**options)
    if not report['ready']:
        raise ValueError(f"Setup required for this video and frames 0-{count-1}. "
            f"Court gaps: {report['court_missing_ranges']}; hoop gaps: {report['hoop_missing_ranges']}. "
            'Run Q7-Q8 before Q9-Q10 mapping and Q11 Basic scoring. Q4-Q5 do not need references. '
            'No reliable automatic court initialization is available; Basic mode also needs a rim/template. '
            'The selected frame count has not been reduced.')
    return report


def storage_status(root, count):
    # A working-space reserve, not a promise about compressed output size.
    free = shutil.disk_usage(Path(root)).free
    reserve = max(512*1024**2, count*128*1024)
    return dict(free_bytes=free, working_reserve_bytes=reserve, enough=free >= reserve)


class WorkflowRun:
    """Record stage completion/failure without accepting an unfinished cache."""
    def __init__(self, root, video, count, *, emit=print, heartbeat_seconds=30):
        if type(count) is not int or not 1 <= count <= video.frames:
            raise ValueError('Workflow frame count must be inside this video.')
        self.root, self.video, self.count = Path(root), video, count
        self.emit, self.heartbeat_seconds = emit, heartbeat_seconds
        self.directory = chart.unique_directory(self.root/'outputs/integration/workflow_runs',video.path.stem)
        self.state = dict(video=video.record(), selected_frames=count, selected_range=[0,count-1],
                          complete_video=count == video.frames, stages={}, status='selected')
        self.save()
        self.emit(f'Selected {count}/{video.frames} frames (0-{count-1}), {count/video.fps:.2f}s, '
                  f'{video.width}x{video.height} at {video.fps:.6f} FPS. '
                  + ('FULL VIDEO.' if count == video.frames else 'EXPLICIT DEVELOPMENT PREFIX.'))
        disk = storage_status(self.root,count)
        self.emit(f"Free workspace: {disk['free_bytes']/1024**3:.1f} GiB; "
                  f"working-space reserve: {disk['working_reserve_bytes']/1024**3:.1f} GiB.")
        self.emit('Frames decode incrementally; observation/event tables grow with duration. '
                  'Completed stages can be reused; interrupted stages restart. No silent frame cap.')

    def save(self):
        chart.json_write(self.directory/'run.json',self.state)

    def assert_scope(self, video, count):
        if video.record() != self.video.record() or count != self.count:
            raise ValueError('Notebook video/range changed. Rerun from Q2; stale stage state rejected.')

    @contextmanager
    def stage(self, name, video, count):
        self.assert_scope(video,count)
        started = time.monotonic()
        record = dict(status='running', selected_frames=count)
        self.state['stages'][name] = record
        self.state['status'] = 'running'
        self.save()
        stop = threading.Event()
        last_message = [0.]

        def progress(message):
            elapsed = time.monotonic()-started
            critical = any(word in str(message).lower() for word in ('fail','stop','restor','reus','finish','complete'))
            match = re.search(r'(\d+)/(\d+)\s*(?:frames|source|$)',str(message))
            final = bool(match and match[1] == match[2])
            if elapsed-last_message[0] < 5 and not critical and not final:
                return
            last_message[0] = elapsed
            suffix = ''
            if match and int(match[1]) and int(match[2]):
                done, total = map(int,match.groups())
                suffix = f'; {100*done/total:.1f}%, estimated remaining {elapsed*(total-done)/done:.0f}s'
            self.emit(f'[{name} +{elapsed:.1f}s] {message}{suffix}')

        def heartbeat():
            while not stop.wait(self.heartbeat_seconds):
                self.emit(f'[{name}] still running, elapsed {time.monotonic()-started:.0f}s; '
                          f'selected scope 0-{count-1}.')

        thread = threading.Thread(target=heartbeat,daemon=True)
        self.emit(f'[{name}] starting, selected scope 0-{count-1}.')
        thread.start()
        try:
            if not storage_status(self.root,count)['enough']:
                raise OSError('Insufficient free workspace for the working-space reserve. '
                              'Free disk space or explicitly choose MAX_TEST_FRAMES; no automatic truncation.')
            yield progress
        except BaseException as exc:
            record.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                          error=str(exc) or type(exc).__name__)
            self.state['status'] = record['status']
            raise
        else:
            record['status'] = 'complete'
            self.state['status'] = 'stage_complete'
        finally:
            stop.set()
            thread.join(timeout=1)
            record['elapsed_seconds'] = time.monotonic()-started
            self.save()
            self.emit(f"[{name}] {record['status']}, {record['elapsed_seconds']:.1f}s. Run record: {self.directory/'run.json'}")
