"""Inference admission only; never grants research-dataset eligibility.

Read existing restriction metadata, never open protected media to build an index.
User-provided sources need no historical annotation/whitelist or rights checkbox.
Absence of an optional attestation is recorded, never converted into consent.
"""
from datetime import datetime, timezone
import math
import cv2

from courtvision.court_registration_v2 import workflow_policy
from courtvision.court_registration_v2.core import digest, read_json
from courtvision.shot_chart import inspect_video
from courtvision.video_paths import get_project_root, resolve_video_path
from .contracts import BackendError


ROOT = get_project_root()
REGISTRY = ROOT / 'data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json'
BASELINE = ROOT / 'data/videos/IMG_3110.MOV'
BASELINE_SHA256 = '9d5cefded6059f305db22fc9f94e9ac706e7778f3e2efd6a6db5fa1c9dde12c2'
PERMISSION = ROOT / 'data/court_registration_v2/provenance/court_a_user_attestation_20261109.json'
MAX_VIDEO_BYTES = 8 * 1024**3
MAX_FRAME_PIXELS = 8192 * 4320
RIGHTS_STATEMENT = 'I affirm that I have the right to process this video with CourtVision for inference.'


def validate_video_metadata(total_frames, fps, width, height):
    """Reject missing/nonfinite/fractional frame grids without scanning the video."""
    values = (total_frames, fps, width, height)
    try:
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError
        if any(int(v) != v for v in (total_frames, width, height)):
            raise ValueError
        if not math.isfinite(total_frames / fps):
            raise ValueError
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise BackendError('invalid_video_metadata',
            'Video metadata must provide a positive whole frame count and resolution, and finite positive FPS. '
            'The frame range cannot be determined safely; select an indexed MP4/MOV with valid metadata.') from exc
    return dict(total_frames=int(total_frames), fps=float(fps), width=int(width), height=int(height),
                duration_seconds=total_frames/fps, duration_is_estimate=True,
                frame_count_source='container_metadata')


def _name(value):
    return str(value or '').replace('\\', '/').rsplit('/', 1)[-1].casefold()


def require_inference_source(recording_id, source_sha256=None):
    """Deny known restrictions by name OR hash, before decoder construction.

    Research train/validation eligibility (including unverified training licenses)
    is deliberately not an inference allowlist. Explicit restrictions still win.
    """
    entry = dict(recording_id=str(recording_id), source_sha256=source_sha256)
    if not workflow_policy.POLICY_PATH.is_file() or not REGISTRY.is_file():
        raise BackendError('restriction_metadata_missing', 'Project restriction metadata is unavailable; restore it before opening videos.')
    try:
        workflow_policy.require_active(entry, 'backend inference')
        registry = read_json(REGISTRY)
        for group in registry['groups']:
            restricted = (group.get('split') in {'test', 'held_out', 'quarantine', 'excluded_by_user'}
                          or group.get('held_out') is True
                          or group.get('status') == 'excluded_by_user'
                          or str(group.get('usage_status', '')).startswith('explicit_restriction'))
            if not restricted:
                continue
            names = {_name(group.get(k)) for k in ('recording_id', 'source_path')}
            hashes = {group.get('source_sha256')}
            # Older registry groups may carry recording identity only in image metadata.
            for row in registry.get('images', []):
                if row.get('court_id') != group.get('court_group_id'):
                    continue
                source = row.get('source') or {}
                names.update(_name(v) for v in (row.get('recording_id'), source.get('video'), source.get('path')))
                hashes.add(source.get('video_sha256'))
            if _name(recording_id) in names - {''} or source_sha256 in hashes - {None}:
                raise ValueError('Known research asset is protected: ' + str(group.get('split') or group.get('usage_status')))
    except (OSError, KeyError, TypeError) as exc:
        raise BackendError('restriction_metadata_invalid', 'Cannot validate project restriction metadata.') from exc
    except ValueError as exc:
        raise BackendError('source_restricted', str(exc), status=403) from exc


def baseline_evidence(path, sha256):
    """Narrow compatibility path for the existing reviewed baseline demo."""
    if path != BASELINE.resolve() or sha256 != BASELINE_SHA256:
        raise BackendError('baseline_source_mismatch', 'The fixed IMG_3110 baseline path or source bytes have changed.', status=409)
    permission = read_json(PERMISSION)
    if permission.get('usage_status') != 'cleared' or not any(
        r.get('recording_id') == BASELINE.name and r.get('match') is True
        and r.get('sha256') == r.get('expected_sha256') == sha256
        for r in permission.get('source_checks', [])
    ):
        raise BackendError('baseline_evidence_invalid', 'The reviewed baseline source evidence no longer matches.')
    return dict(kind='reviewed_baseline', evidence=str(PERMISSION), evidence_sha256=digest(PERMISSION))


def admit_video(video_source, *, rights_confirmed=False, declared_by=None, max_bytes=MAX_VIDEO_BYTES):
    """Check identity/limits/restrictions before decoding; return immutable admission data."""
    if type(rights_confirmed) is not bool:
        raise BackendError('invalid_request', 'rights_confirmed must be a boolean.')
    if declared_by is not None and (not isinstance(declared_by, str) or not declared_by.strip() or len(declared_by) > 200):
        raise BackendError('invalid_request', 'declared_by must be a nonempty name of at most 200 characters, or omitted.')
    try:
        require_inference_source(video_source)
        path = resolve_video_path(video_source)
        require_inference_source(path)  # Also check a symlink's resolved identity.
        before = path.stat()
        stamp = (before.st_size, before.st_mtime_ns)
        if not 0 < before.st_size <= max_bytes:
            raise BackendError('video_size_limit', f'Video must be nonempty and no larger than {max_bytes:,} bytes.', status=413)
        sha256 = digest(path)
        require_inference_source(path, sha256)
        if rights_confirmed:
            declaration = dict(kind='user_declaration', affirmed=True, statement=RIGHTS_STATEMENT,
                               declared_by=declared_by.strip() if declared_by else None)
        elif path == BASELINE.resolve():
            declaration = baseline_evidence(path, sha256)
        else:
            declaration = dict(kind='user_provided', rights_attestation='not_provided',
                               session_label=declared_by.strip() if declared_by else None)
        # Bound native image allocation before inspect_video decodes its first frame.
        cap = cv2.VideoCapture(str(path))
        try:
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if w > 8192 or h > 8192 or w * h > MAX_FRAME_PIXELS:
                raise BackendError('video_resolution_limit', 'Video exceeds the native resolution limit (8192 per side, 8192 x 4320 pixels).')
            if cap.isOpened():
                validate_video_metadata(cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS), w, h)
        finally:
            cap.release()
        video = inspect_video(path)  # Actual first-frame decode + native grid/FPS/count validation.
        after = path.stat()
        if stamp != (after.st_size, after.st_mtime_ns) or video.sha256 != sha256:
            raise BackendError('source_changed', 'Video changed during admission; select it again.', status=409)
        declaration.update(recorded_at=datetime.now(timezone.utc).isoformat(), source_sha256=sha256,
                           scope='inference_only', grants_dataset_eligibility=False)
        return video, stamp, declaration
    except BackendError:
        raise
    except (OSError, ValueError, TypeError, OverflowError, cv2.error) as exc:
        raise BackendError('invalid_video', str(exc)) from exc
