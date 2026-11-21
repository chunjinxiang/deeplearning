"""Validate room-only input recovery with frozen models and saved court replays.

Room labels are provisional assistant reviews. Demo4 informed selection here,
so these are development/regression results, not independent test accuracy.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from courtvision.core import Detection
from courtvision.room_inputs import prepare_room_input, score_room_input
from app.live.regions import ShootingRegions


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def previous_score(models, case, xy, model):
    raw, info = prepare_room_input(models.sampler, xy, case['start'], case['end'],
                                   case['hoop'], case['anchor'], case['points'])
    good = (raw is not None and info['observed'] >= models.config['features']['minimum_observed_points']
            and info['observed_before'] and info['observed_after'] and info['post_contact_observations'] >= 3)
    return models.classifiers[model].predict(raw[None])[0]['predicted'] if good else 'unknown'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--logs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--court', action='store_true')
    parser.add_argument('--allow-missing-logs', action='store_true',
                        help='Record unavailable raw room replays explicitly; still run saved inputs and court checks.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('room_v2_engine', ROOT/'live-demo/engine.py')
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.ASSETS = args.assets
    models = engine.Models('cpu')
    report = dict(room=[], rows=[], replay=[], cutoffs=[], court=[], frozen={}, unavailable_logs=[])
    frozen = json.loads((ROOT/'docs/data/mini_room_tracking_v1/protected.json').read_text())
    for name, expected in frozen.items():
        path = ROOT/name
        if not path.is_file():
            path = args.assets.parents[1]/name
        assert digest(path) == expected, name
        report['frozen'][name] = expected
    source = ROOT/'docs/data/room_input_recovery_v2/inputs.json'
    report['fixture_sha256'] = digest(source)
    cases = json.loads(source.read_text())
    old34 = json.loads((ROOT/'docs/data/room_input_profile_v1/verification.json').read_text())['room']
    old20 = json.loads((ROOT/'docs/data/room_demo4_review_20261121/report.json').read_text())['rows']
    for model in ['cnn', 'gru']:
        for case in cases:
            a, b = case['start'], case['end']
            xy = np.full((b-a+1, 2), np.nan)
            for tick, x, y in case['positions']:
                xy[tick-a] = [x, y]
            before = previous_score(models, case, xy, model)
            ds, shot = case['dataset'], case['shot']
            if ds != 'demo4':
                expected = next(r for r in old34 if r['dataset'] == ds and r['model'] == model)['rows'][shot-1]['updated']
                assert before == expected, (ds, shot, model, before, expected)
            elif model == 'cnn':
                assert before == old20[shot-1]['room_on']
            result = score_room_input(models, xy, a, b, case['hoop'], case['anchor'], case['points'], model)
            pred = result['predictions'][model]
            row = dict(dataset=ds, shot=shot, model=model, actual=case['label'], previous=before,
                       updated=pred['predicted'], made_score=pred.get('made_score'),
                       reason=pred['reason'], metadata=result['room_input'])
            assert not (before == case['label'] != pred['predicted']), ('lost correct', row)
            assert not (before == 'unknown' and pred['predicted'] not in ['unknown', case['label']]), ('new wrong', row)
            if model == 'gru':
                assert before == pred['predicted'], row
            report['rows'].append(row)
        for ds in ['demo2', 'demo3', 'demo4']:
            rows = [r for r in report['rows'] if r['model'] == model and r['dataset'] == ds]
            report['room'].append(dict(dataset=ds, model=model, attempts=len(rows),
                previous_correct=sum(r['previous'] == r['actual'] for r in rows),
                correct=sum(r['updated'] == r['actual'] for r in rows),
                wrong=sum(r['updated'] not in ['unknown', r['actual']] for r in rows),
                unknown=sum(r['updated'] == 'unknown' for r in rows),
                recovered=[r['shot'] for r in rows if r['updated'] == r['actual'] != r['previous']],
                lost_correct=[]))
    print(report['room'], flush=True)

    # Full runtime replays where the original logs still exist. Demo3 has its
    # exact saved per-event inputs, but the original JSONL is no longer local.
    for ds, name, expected_hash in [
        ('demo2', '20261118T162258Z-1b5b7ff9.jsonl', 'd0f4fbf4cdf34716c65a44e1ad0039fa859b0fdb2c18fe61a15a9f8d8a467cab'),
        ('demo4', '20261121T075632Z-0d923473.jsonl', None)]:
        path = args.logs/name
        if not path.is_file():
            path = ROOT/'outputs/room_diagnostics_20261119/inputs'/name
        if not path.is_file() and args.allow_missing_logs:
            report['unavailable_logs'].append(dict(dataset=ds, file=name,
                skipped='Full runtime replay and cutoff checks; saved event inputs still tested.'))
            print('Unavailable raw log:', name, flush=True)
            continue
        if ds == 'demo4':
            saved_report = json.loads((ROOT/'docs/data/room_demo4_review_20261121/report.json').read_text())
            expected_hash = next(s['sha256'] for s in saved_report['sessions'] if s['file'] == name)
        assert digest(path) == expected_hash
        logged = [json.loads(line) for line in path.read_text().splitlines()]
        obs = [(r['seconds'], [Detection(d['label'], d['confidence'], tuple(d['xyxy']))
                for d in r['accepted_detections']]) for r in logged if r['kind'] == 'frame']
        for model in ['cnn', 'gru']:
            session = engine.LiveSession(models, 1280, model, room_recovery=True)
            for t, detections in obs:
                session.update_detections(detections, t)
            final = session.finish()
            assert final == session.finish() and final['pending'] == 0
            events = sorted(session.recovery.events, key=lambda e:e['anchor_tick'])
            expected = [r for r in report['rows'] if r['dataset'] == ds and r['model'] == model]
            fixture = [c for c in cases if c['dataset'] == ds]
            assert len(events) == len(expected)
            for event, row, case in zip(events, expected, fixture):
                assert event['anchor_tick'] == case['anchor']
                np.testing.assert_array_equal(event['positions'], case['positions'])
                assert event['predictions'][model]['predicted'] == row['updated']
                assert event['room_input'] == row['metadata']
            report['replay'].append(dict(dataset=ds, model=model, frames=len(obs), events=len(events),
                                         counts=final['counts'], idempotent_stop=True, input_sha256=digest(path)))
        # Genuine truncations: no artificial future observations on Stop.
        for shot in ([2,4] if ds == 'demo2' else [1,19,20]):
            anchor = next(c['anchor']/30 for c in cases if c['dataset'] == ds and c['shot'] == shot)
            for delta in [.1,.7]:
                session = engine.LiveSession(models, 1280, 'cnn', room_recovery=True)
                for t, detections in obs:
                    if t > anchor+delta: break
                    session.update_detections(detections, t)
                final = session.finish()
                assert final == session.finish() and final['pending'] == 0
                recent = [e for e in session.recovery.events if abs(e['anchor_tick']/30-anchor)<.8]
                assert recent, (ds,shot,delta)
                for event in recent:
                    assert event['end_tick'] <= session.recovery.last_tick
                    if not event['ending_complete']:
                        assert event['predictions']['cnn']['predicted'] == 'unknown'
                report['cutoffs'].append(dict(dataset=ds,shot=shot,seconds_after_anchor=delta,
                    predictions=[e['predictions']['cnn'] for e in recent]))

    if args.court:
        reference = json.loads((ROOT/'docs/data/room_tracking_recovery_v2/report.json').read_text())['verification']['baseline_fingerprints']
        datasets = [('court21', ROOT/'outputs/upload_long_clip_v1/detections.jsonl',3840),
                    ('court44', ROOT/'outputs/live_development_replay_v1/detections.jsonl',1280)]
        protocol = json.loads((ROOT/'outputs/new_visit_live_cnn_gru_v1/protocol.json').read_text())
        datasets += [(c['clip_id'],ROOT/'outputs/new_visit_live_cnn_gru_v1'/c['clip_id']/'detections.jsonl',1280) for c in protocol['clips']]
        for name,path,width in datasets:
            region = ShootingRegions(name=='court21')
            if name=='court21':
                region.shape=(2160,3840);region.frame_id=0
                region.configure(dict(frame_id=0,confirmed=True,basket=[1230,690,1485,870],shooting=[0,0,3840,2160]))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            obs = [(r['seconds'],region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']])) for r in rows]
            for fps,stride in ([(30,1)] if name.startswith('court') else [(30,1),(10,3),(5,6)]):
                session = engine.LiveSession(models,width,'gru')
                def both(xy,a,b,h):
                    return dict(predictions={m:dict(predicted=p if p in ['made','missed'] else 'unknown',
                        reason='neural_model' if p in ['made','missed'] else 'insufficient_track',observed=n)
                        for m in ['gru','cnn'] for p,n in [models.score(xy,a,b,h,m)]})
                session.recovery.score = both
                for t,detections in obs:
                    if round(t*30)%stride == 0:session.update_detections(detections,t)
                final = session.finish()
                assert final == session.finish() and final['pending'] == 0
                key=f'{name}::baseline' if name.startswith('court') else f'{name}::{fps}::baseline'
                fingerprint=hashlib.sha256(json.dumps(session.recovery.events,sort_keys=True).encode()).hexdigest()
                assert fingerprint == reference[key], key
                report['court'].append(dict(dataset=name,fps=fps,events=len(session.recovery.events),
                                           both_models_exact=True,sha256=fingerprint))
                print('Unchanged court replay:', key, flush=True)
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Saved verification:', args.output, flush=True)


if __name__ == '__main__':
    main()
