"""Shot Event 1.1: import, release-time resolution and counts, independent of CV.

Keeps the 1.0 provider field names. Unknown evidence stays null; no event creates
player observations or changes an outcome. All values are model predictions.
"""
from copy import deepcopy
import colorsys
import hashlib
import json
import math
import re

import jsonschema
import numpy as np

from .contracts import BackendError, COORDINATES

EVENT_VERSION = '1.1'
MAX_EVENTS = 5000
MAX_IMPORT_BYTES = 8 * 1024**2
IDENTIFIER = {'type': 'string', 'minLength': 1, 'maxLength': 160, 'pattern': r'^[A-Za-z0-9_.:-]+$'}
NULL_FRAME = {'type': ['integer', 'null'], 'minimum': 0}
NULL_TIME = {'type': ['number', 'null'], 'minimum': 0}
NULL_SCORE = {'type': ['number', 'null'], 'minimum': 0, 'maximum': 1}
FIELDS = dict(
    schema_version={'enum': ['1.0', EVENT_VERSION]}, shot_id=IDENTIFIER,
    release_frame=NULL_FRAME, release_timestamp=NULL_TIME,
    outcome_frame=NULL_FRAME, outcome_timestamp=NULL_TIME,
    outcome={'type': 'string', 'description': 'made / missed / unknown; case-insensitive; legacy miss becomes missed'},
    confidence=NULL_SCORE, shot_attempt_confidence=NULL_SCORE,
    outcome_source=IDENTIFIER, shooter_track_id={'type': ['string', 'null'], 'maxLength': 200},
    release_court_xy={'anyOf': [{'type': 'null'}, {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': {'type': 'number'}}]},
    coordinate_system={'type': ['object', 'null']},
    association_status={'enum': ['associated_estimate', 'unassociated']},
    mapping_status={'enum': ['mapped', 'mapped_extrapolated', 'unavailable', 'rejected']},
    evidence={'type': 'object'}, uncertainty={'type': 'object'},
    source_sha256={'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
    session_id=IDENTIFIER, run_id=IDENTIFIER,
    player_label={'type': ['string', 'null'], 'readOnly': True},
    player_color={'type': ['string', 'null'], 'readOnly': True},
    association_reasons={'type': 'array', 'items': {'type': 'string'}, 'readOnly': True},
    mapping_reasons={'type': 'array', 'items': {'type': 'string'}, 'readOnly': True},
    position_provenance={'type': 'object', 'readOnly': True})
SHOT_INPUT_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['shot_id', 'outcome', 'outcome_source'], 'properties': deepcopy(FIELDS)}
SHOT_EVENT_SCHEMA = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'CourtVision Shot Event 1.1', 'type': 'object', 'additionalProperties': False,
    'required': list(FIELDS), 'properties': deepcopy(FIELDS)}
SHOT_EVENT_SCHEMA['properties']['schema_version'] = {'const': EVENT_VERSION}
SHOT_EVENT_SCHEMA['properties']['outcome'] = {'enum': ['made', 'missed', 'unknown']}
SHOT_EVENT_SCHEMA['properties']['mapping_status'] = {'enum': ['mapped', 'mapped_extrapolated', 'unavailable']}
SHOT_IMPORT_SCHEMA = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
    'type': 'object', 'additionalProperties': False,
    'required': ['schema_version', 'source_sha256', 'run_id', 'events'],
    'properties': dict(schema_version={'enum': ['1.0', EVENT_VERSION]}, source_sha256=FIELDS['source_sha256'],
        run_id=IDENTIFIER, session_id=IDENTIFIER,
        events={'type': 'array', 'maxItems': MAX_EVENTS, 'items': SHOT_INPUT_SCHEMA},
        # Existing saved baseline collections can be imported directly into their run.
        analysis_id=IDENTIFIER, frame_range={'type': 'array', 'items': {'type': 'integer'}, 'minItems': 2, 'maxItems': 2},
        diagnostics={'type': 'object'}, data_kind={'enum': ['model_predictions', 'synthetic_demo']},
        import_result={'type': 'object'}, summary={'type': 'object'}, filename={'type': 'string'},
        fps={'type': 'number'}, coordinate_system={'type': 'object'})}
SHOT_COLLECTION_SCHEMA = {'type': 'object', 'required': ['schema_version', 'events'],
    'properties': dict(SHOT_IMPORT_SCHEMA['properties'], schema_version={'enum': ['1.0', EVENT_VERSION]},
        events={'type': 'array', 'items': SHOT_EVENT_SCHEMA}, status={'type': 'string'})}
COUNT_SCHEMA = {'type': 'object', 'properties': {k: {'type': 'integer', 'minimum': 0} for k in
    ['total_events','made','missed','classified_attempts','unknown','unassociated_events','unlocalized_events',
     'extrapolated_events','plotted_events']}}
COUNT_SCHEMA['properties']['shooting_percentage'] = {'type': ['number', 'null'], 'minimum': 0, 'maximum': 100}
SUMMARY_SCHEMA = {'type': 'object', 'required': ['overall', 'players'], 'properties': {
    'schema_version': {'const': EVENT_VERSION}, 'overall': COUNT_SCHEMA,
    'players': {'type': 'array', 'items': {'type': 'object', 'properties': dict(COUNT_SCHEMA['properties'],
        shooter_track_id=IDENTIFIER,player_label={'type':'string'},player_color={'type':'string'})}},
    'analysis_id': {'type': ['string','null']}, 'data_kind': {'enum':['model_predictions','synthetic_demo']},
    'denominator': {'type':'string'}, 'note': {'type':'string'}}}
ARTIFACT_SCHEMA = {'type': 'object', 'required': ['status', 'files'], 'properties': {
    'status': {'enum': ['ready', 'not_rendered']}, 'artifact_id': IDENTIFIER, 'analysis_id': IDENTIFIER,
    'session_id': IDENTIFIER,'run_id': IDENTIFIER,'source_sha256': FIELDS['source_sha256'],
    'data_kind': {'enum':['model_predictions','synthetic_demo']},
    'files': {'type':'array','items':{'type':'object','required':['name','url','media_type','bytes','sha256'],
        'properties':dict(name={'type':'string'},url={'type':'string'},media_type={'type':'string'},
                          bytes={'type':'integer'},sha256=FIELDS['source_sha256'])}}}}


def checked_json(value, schema):
    try:
        encoded = json.dumps(value, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, OverflowError) as exc:
        raise BackendError('invalid_shot_events', 'Shot data must be finite JSON.') from exc
    if len(encoded) > MAX_IMPORT_BYTES:
        raise BackendError('shot_import_too_large', 'Shot JSON exceeds 8 MiB.', status=413)
    try:
        jsonschema.Draft202012Validator(schema).validate(value)
    except jsonschema.ValidationError as exc:
        location = '.'.join(map(str, exc.absolute_path)) or 'document'
        raise BackendError('invalid_shot_events', f'{location}: {exc.message}') from exc


class JsonShotProvider:
    """Data-only adapter: parses no Python, model files, URLs or pickle payloads."""
    def __init__(self, document):
        self.document = deepcopy(document)

    def analyze(self, context):
        checked_json(self.document, SHOT_IMPORT_SCHEMA)
        check_identity(self.document, context)
        if self.document.get('data_kind', 'model_predictions') != context.data_kind:
            raise BackendError('shot_data_kind_mismatch', 'Synthetic demo data and model predictions must use separate sessions.')
        if 'frame_range' in self.document and self.document['frame_range'] != [context.start_frame, context.end_frame]:
            raise BackendError('shot_identity_mismatch', 'Shot frame range differs from this processed run.', status=409)
        return dict(events=self.document['events'], diagnostics={'provider': 'json_import', 'ground_truth': False})


def check_identity(value, context):
    expected = dict(source_sha256=context.video.sha256, run_id=context.run_id, session_id=context.session_id)
    for key, wanted in expected.items():
        if key in value and value[key] != wanted:
            raise BackendError('shot_identity_mismatch', f'{key} does not match the current video/session/run.', status=409)


def player_style(track_id, label=None):
    """Color is identity, never outcome. Stable even when only a subset is shown."""
    match = re.search(r':T([1-9][0-9]*)$', track_id)
    number = int(match[1]) if match else int(hashlib.sha256(track_id.encode()).hexdigest()[:8], 16) + 5
    palette = ['#007A52', '#1964B3', '#C75C0C', '#7846A6']
    if number <= 4:
        color = palette[number-1]
    else:
        rgb = colorsys.hsv_to_rgb((number*.61803398875) % 1, .72, .66)
        color = '#' + ''.join(f'{round(c*255):02x}' for c in rgb)
    return dict(player_label=label or (f'Player {number}' if match else track_id), player_color=color)


def _time_pair(event, stem, context, provenance):
    frame, stamp = event.get(stem+'_frame'), event.get(stem+'_timestamp')
    if frame is None and stamp is None:
        return None, None
    fps = context.video.fps
    if frame is None:
        frame = int(math.floor(stamp*fps+.5))
        provenance[stem+'_frame_basis'] = 'nearest_frame_to_reported_timestamp'
    elif stamp is None:
        stamp = frame/fps
        provenance[stem+'_timestamp_basis'] = 'reported_frame_divided_by_fps'
    if (not context.start_frame <= frame <= context.end_frame or
            abs(stamp-frame/fps) > .5/fps+1e-6 or
            not context.start_frame/fps-1e-6 <= stamp <= (context.end_frame+.5)/fps+1e-6):
        raise BackendError('invalid_shot_events', f'{event["shot_id"]}: {stem} frame/time is outside this run or inconsistent (tolerance half a frame).')
    return frame, stamp


def normalize_events(events, context):
    checked_json(events, {'type': 'array', 'maxItems': MAX_EVENTS, 'items': SHOT_INPUT_SCHEMA})
    rows = {}
    def row(frame):
        if frame not in rows:
            rows[frame] = context.get_result(frame)
        return rows[frame]
    answer = []
    for original in events:
        e = deepcopy(original)
        check_identity(e, context)
        outcome = e['outcome'].strip().casefold()
        if outcome == 'miss': outcome = 'missed'
        if outcome not in {'made', 'missed', 'unknown'}:
            raise BackendError('invalid_shot_events', f'{e["shot_id"]}: outcome must be made, missed or unknown.')
        provenance = dict(kind='unavailable', requested_shooter_track_id=e.get('shooter_track_id'),
            supplied_release_court_xy=e.get('release_court_xy'), supplied_coordinate_system=e.get('coordinate_system'))
        release, rt = _time_pair(e, 'release', context, provenance)
        decision, dt = _time_pair(e, 'outcome', context, provenance)
        if release is None and decision is None:
            raise BackendError('invalid_shot_events', f'{e["shot_id"]}: provide an outcome or release frame/timestamp to align the event.')
        if release is not None and decision is not None and (release > decision or rt > dt+1e-6):
            raise BackendError('invalid_shot_events', f'{e["shot_id"]}: release cannot follow outcome.')
        coords = e.get('coordinate_system')
        if coords is not None and any(coords.get(k) != COORDINATES[k] for k in ('id', 'units')):
            raise BackendError('invalid_shot_coordinates', 'Coordinates must use local_paint_unit_v1 / unitless, never template units or metres.')
        for k in ('origin', 'u_axis', 'v_axis', 'paint_corners', 'physical_dimensions_verified'):
            if coords is not None and k in coords and coords[k] != COORDINATES[k]:
                raise BackendError('invalid_shot_coordinates', f'Incompatible coordinate_system.{k}.')
        requested = e.get('shooter_track_id')
        pid = None; person = None; identity_row = None; association_reasons = []; mapping_reasons = []
        if e.get('association_status') == 'unassociated':
            association_reasons = ['provider_withheld_shooter']
        elif requested:
            # An outcome-time identity can support counts when release is unknown,
            # but its later location must never be used for a shot chart.
            identity_frame = release if release is not None else decision
            identity_row = row(identity_frame)
            person = next((p for p in identity_row['players'] if p.get('association', {}).get('id') == requested
                           and p['association'].get('reliable')), None)
            if person is not None and identity_row['registration']['valid']:
                pid = requested
                association_reasons = ['identity_verified_at_release' if release is not None else 'identity_verified_at_outcome_only']
            else:
                association_reasons = ['shooter_not_reliable_at_release' if release is not None else 'shooter_not_reliable_at_event']
        else:
            association_reasons = ['shooter_not_provided']
        xy = None; status = 'unavailable'
        if release is None:
            mapping_reasons = ['release_time_unknown']
        elif pid is None:
            mapping_reasons = ['shooter_unassociated']
        elif e.get('mapping_status') in {'unavailable', 'rejected'}:
            # Preserve an explicit provider abstention, including baseline contact
            # checks that are stricter than a generic accepted player estimate.
            mapping_reasons = ['provider_withheld_location']
        else:
            estimate = person.get('position_estimate', {})
            if person['court_xy'] is None:
                mapping_reasons = person.get('reasons') or ['release_mapping_rejected']
            elif estimate.get('status') == 'suppressed':
                mapping_reasons = estimate.get('reasons') or ['release_contact_uncertain']
            else:
                estimated = estimate.get('court_xy')
                candidate = estimated if estimated is not None else person['court_xy']
                supplied = e.get('release_court_xy')
                if supplied is not None and coords is None:
                    mapping_reasons = ['supplied_coordinate_system_missing']
                elif supplied is not None and not any(np.allclose(supplied, point, atol=1e-8, rtol=0)
                        for point in [person['court_xy'], estimated] if point is not None):
                    mapping_reasons = ['supplied_position_not_validated_at_release']
                else:
                    xy = list(supplied if supplied is not None else candidate)
                    status = person['mapping_status']
                    provenance.update(kind='supplied_validated' if supplied is not None else
                        ('release_frame_estimate' if estimated is not None else 'release_frame_raw'),
                        frame_index=release, backend_uncertainty=deepcopy(person.get('uncertainty', {})),
                        estimate_reasons=estimate.get('reasons', []), measured_floor_contact=False)
                    if status == 'mapped_extrapolated': mapping_reasons = ['extrapolated_release_position']
        style = player_style(pid, person['association'].get('label')) if pid else dict(player_label=None, player_color=None)
        normalized = dict(schema_version=EVENT_VERSION, shot_id=e['shot_id'],
            source_sha256=context.video.sha256, session_id=context.session_id, run_id=context.run_id,
            release_frame=release, release_timestamp=rt, outcome_frame=decision, outcome_timestamp=dt,
            outcome=outcome, confidence=e.get('confidence'), shot_attempt_confidence=e.get('shot_attempt_confidence'),
            outcome_source=e['outcome_source'], shooter_track_id=pid, release_court_xy=xy,
            coordinate_system=deepcopy(COORDINATES), association_status='associated_estimate' if pid else 'unassociated',
            mapping_status=status, association_reasons=association_reasons, mapping_reasons=mapping_reasons,
            evidence=e.get('evidence', {}), uncertainty=e.get('uncertainty', {}), position_provenance=provenance, **style)
        jsonschema.Draft202012Validator(SHOT_EVENT_SCHEMA).validate(normalized)
        answer.append(normalized)
    return answer


def merge_events(existing, incoming):
    """One ID per run. Identical retries are no-ops; conflicts reject the batch."""
    result = {e['shot_id']: deepcopy(e) for e in existing}
    added = duplicates = 0
    # Derived presentation/provenance is not a different prediction on reimport.
    keys = ['shot_id', 'source_sha256', 'run_id', 'release_frame', 'release_timestamp', 'outcome_frame',
            'outcome_timestamp', 'outcome', 'confidence', 'shot_attempt_confidence', 'outcome_source',
            'shooter_track_id', 'release_court_xy', 'evidence', 'uncertainty']
    for e in incoming:
        previous = result.get(e['shot_id'])
        if previous is not None:
            if any(previous.get(k) != e.get(k) for k in keys):
                raise BackendError('shot_conflict', f'Shot ID {e["shot_id"]} already has a different prediction. No events were imported.', status=409)
            duplicates += 1
        else:
            result[e['shot_id']] = deepcopy(e); added += 1
    if len(result) > MAX_EVENTS:
        raise BackendError('shot_import_too_large', f'At most {MAX_EVENTS} unique shots per run.', status=413)
    return list(result.values()), dict(added=added, duplicates=duplicates, total=len(result))


def shot_summary(events):
    unique, _ = merge_events([], events)
    def counts(rows):
        made = sum(e['outcome'] == 'made' for e in rows)
        missed = sum(e['outcome'] == 'missed' for e in rows)
        return dict(total_events=len(rows), made=made, missed=missed, classified_attempts=made+missed,
            shooting_percentage=round(100*made/(made+missed), 1) if made+missed else None,
            unknown=sum(e['outcome'] == 'unknown' for e in rows),
            unassociated_events=sum(e['shooter_track_id'] is None for e in rows),
            unlocalized_events=sum(e['release_court_xy'] is None for e in rows),
            extrapolated_events=sum(e['mapping_status'] == 'mapped_extrapolated' for e in rows),
            plotted_events=sum(e['release_court_xy'] is not None and e['outcome'] != 'unknown' for e in rows))
    players = {}
    for e in unique:
        if e['shooter_track_id'] is not None: players.setdefault(e['shooter_track_id'], []).append(e)
    return dict(schema_version=EVENT_VERSION, denominator='made / (made + missed)', overall=counts(unique),
        players=[dict(shooter_track_id=pid, player_label=rows[0]['player_label'], player_color=rows[0]['player_color'],
                      **counts(rows)) for pid, rows in sorted(players.items(), key=lambda item: item[1][0]['player_label'])],
        note='Model predictions, not reviewed ground truth. Unknown is excluded from classified attempts; missing locations do not remove outcomes.')
