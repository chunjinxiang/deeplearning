"""Reproduce reflection/phase trials and replay demo5 with unchanged assets.

These are development regressions, not independent test accuracy. Only demo5
logged shots 3 and 4 have provisional labels; other outputs must stay unchanged.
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
from courtvision.room_inputs import prepare_cnn_room_input, score_room_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folder = ROOT/'docs/data/room_reflection_v3'
    cases = json.loads((folder/'inputs.json').read_text())
    previous = json.loads((folder/'baseline.json').read_text())
    spec = importlib.util.spec_from_file_location('reflection_engine', ROOT/'live-demo/engine.py')
    engine = importlib.util.module_from_spec(spec); spec.loader.exec_module(engine)
    engine.ASSETS = args.assets
    models = engine.Models('cpu')

    def inputs(case, shift=0):
        a,b,anchor,h = case['start'],case['end'],case['anchor'],case['hoop']
        xy = np.full((b-a+1,2),np.nan)
        for tick,x,y in case['positions']: xy[tick-a] = [x,y]
        raw,info = prepare_cnn_room_input(models.sampler,xy,a,b,h,anchor,case['points'])
        if shift:
            points = {int(t):(x,y) for t,x,y in case['points']}
            for tick in info['recovered_ticks']: xy[tick-a] = points[tick]
            scale = info['time_scale']
            frames = np.linspace(max(a,anchor+shift-round(.75*30*scale)),
                                 min(b,anchor+shift+round(1.25*30*scale)),32).astype(int)
            seen = np.flatnonzero(np.isfinite(xy).all(1))+a
            for j,tick in enumerate(frames):
                if len(seen):
                    nearest = seen[np.argmin(abs(seen-tick))]
                    if abs(nearest-tick)<=1: frames[j] = nearest
            raw = models.sampler.trajectory_features(xy,a,frames,h); raw[:,2:4] *= scale
        return xy,raw,info

    prepared = [inputs(c) for c in cases]
    raw = np.array([r for _,r,_ in prepared])
    scores = np.array([p['made_score'] for p in models.cnn.predict(raw)])
    np.testing.assert_allclose(scores,previous['scores'],atol=1e-6,rtol=0)
    flipped = raw.copy(); flipped[:,:,[0,2]] *= -1
    variants = {'horizontal_average':(scores+np.array([p['made_score'] for p in models.cnn.predict(flipped)]))/2}
    for radius in [1,2,3]:
        phase_scores = [scores]
        for shift in [-radius,radius]:
            shifted = np.array([inputs(c,shift)[1] for c in cases])
            phase_scores.append(np.array([p['made_score'] for p in models.cnn.predict(shifted)]))
        variants[f'phase_average_{radius}'] = np.mean(phase_scores,axis=0)
    report = dict(cases=len(cases), labelled=sum(c['label'] is not None for c in cases),
                  experiments=[],rows=[],replay={},cutoffs=[])
    for name,probabilities in variants.items():
        preds = ['unknown' if old=='unknown' else ('made' if p>=.5 else 'missed')
                 for old,p in zip(previous['predictions'],probabilities)]
        changes = [dict(dataset=c['dataset'],shot=c['shot'],actual=c['label'],previous=old,updated=new)
                   for c,old,new in zip(cases,previous['predictions'],preds) if old!=new]
        lost = [r for r in changes if r['actual'] is not None and r['previous']==r['actual']]
        report['experiments'].append(dict(name=name,correct=sum(c['label']==p for c,p in zip(cases,preds)),
            lost_correct=lost,changes=changes,scores=probabilities.tolist()))
    chosen = report['experiments'][0]
    assert chosen['changes'] == [dict(dataset='demo5',shot=3,actual='made',previous='missed',updated='made')]
    for i,(case,(xy,_,_)) in enumerate(zip(cases,prepared)):
        result = score_room_input(models,xy,case['start'],case['end'],case['hoop'],case['anchor'],case['points'],'cnn')
        pred = result['predictions']['cnn']
        expected = 'unknown' if previous['predictions'][i]=='unknown' else ('made' if variants['horizontal_average'][i]>=.5 else 'missed')
        assert pred['predicted']==expected
        if expected!='unknown': np.testing.assert_allclose(pred['made_score'],variants['horizontal_average'][i],atol=1e-6,rtol=0)
        report['rows'].append(dict(dataset=case['dataset'],shot=case['shot'],actual=case['label'],
            previous=previous['predictions'][i],updated=expected,previous_score=previous['scores'][i],
            made_score=pred.get('made_score'),metadata=result['room_input']))

    review = json.loads((ROOT/'docs/data/room_demo5_review/report.json').read_text())
    assert hashlib.sha256(args.log.read_bytes()).hexdigest()==review['log_sha256']
    logged = [json.loads(line) for line in args.log.read_text().splitlines()]
    obs = [(r['seconds'],[Detection(d['label'],d['confidence'],tuple(d['xyxy']))
            for d in r['accepted_detections']]) for r in logged if r['kind']=='frame']
    old_events = json.loads((folder/'baseline_events.json').read_text())
    for room in [False,True]:
        session = engine.LiveSession(models,1280,'cnn',room_recovery=room)
        for t,detections in obs: session.update_detections(detections,t)
        final = session.finish()
        assert final==session.finish() and final['pending']==0
        events = sorted(session.recovery.events,key=lambda e:e['anchor_tick'])
        old = sorted(old_events['on' if room else 'off'],key=lambda e:e['anchor_tick'])
        assert len(events)==len(old)
        if not room: assert events==old
        else:
            fixture = [c for c in cases if c['dataset']=='demo5']
            expected = [r for r in report['rows'] if r['dataset']=='demo5']
            for event,before,case,row in zip(events,old,fixture,expected):
                assert {k:v for k,v in event.items() if k not in ['predictions','room_input']} == {k:v for k,v in before.items() if k not in ['predictions','room_input']}
                np.testing.assert_array_equal(event['positions'],case['positions'])
                assert event['room_input']==row['metadata']
                assert event['predictions']['cnn']['predicted']==row['updated']
        report['replay']['on' if room else 'off'] = dict(frames=len(obs),events=len(events),counts=final['counts'],
            idempotent_stop=True,unchanged_tracks_and_proposals=True)
    for delta in [.1,.7]:
        anchor = next(c['anchor']/30 for c in cases if c['dataset']=='demo5' and c['shot']==3)
        session = engine.LiveSession(models,1280,'cnn',room_recovery=True)
        for t,detections in obs:
            if t>anchor+delta: break
            session.update_detections(detections,t)
        final = session.finish()
        assert final==session.finish() and final['pending']==0
        target = [e for e in session.recovery.events if abs(e['anchor_tick']/30-anchor)<.8]
        assert target
        for event in target:
            assert event['end_tick']<=session.recovery.last_tick
            assert not event['ending_complete'] and event['predictions']['cnn']['predicted']=='unknown'
        report['cutoffs'].append(dict(seconds_after_anchor=delta,unchanged_incomplete_ending_guard=True))
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(cases=report['cases'],labelled=report['labelled'],correct=chosen['correct'],
                         changes=chosen['changes'],replay=report['replay'],cutoffs=report['cutoffs']),indent=2))


if __name__=='__main__': main()
