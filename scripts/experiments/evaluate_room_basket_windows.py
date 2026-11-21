"""Bounded, offline input ablations. Does not modify the runtime or checkpoints."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--package', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
PKG = args.package.resolve()
OUT = args.output.resolve(); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('basket_review_engine', ROOT/'live-demo/engine.py')
engine = importlib.util.module_from_spec(spec); spec.loader.exec_module(engine)
engine.ASSETS = PKG/'live-demo/assets'
models = engine.Models('cpu')
from courtvision.room_inputs import prepare_cnn_room_input, score_room_input

release = json.loads((PKG/'release_info.json').read_text(encoding='utf8'))
frozen = release['frozen_sha256']
for name, digest in frozen.items():
    assert hashlib.sha256((PKG/name).read_bytes()).hexdigest() == digest

oldout = ROOT/'outputs/room_head_recovery_v1'
captured = json.loads((oldout/'input_cases.json').read_text(encoding='utf8'))
events = json.loads((oldout/'room_trial_events.json').read_text(encoding='utf8'))
labels = json.loads((oldout/'room_trial.json').read_text(encoding='utf8'))['rows']
cases = []
for ds, variants in events.items():
    for ordinal, event in enumerate(variants['after'], 1):
        matches = [c for c in captured.values() if c['dataset'] == ds and c['variant'] == 'after'
                   and c['event_id'] == event['event_id'] and c['anchor'] == event['anchor_tick']]
        assert len(matches) == 1, (ds, ordinal, len(matches))
        c = matches[0].copy()
        xy = np.full((c['end']-c['start']+1, 2), np.nan)
        for t, x, y in c['positions']: xy[int(t)-c['start']] = [x, y]
        near = [r for r in labels if r['dataset'] == ds and r['model'] == 'cnn'
                and abs(r['anchor']-event['anchor_tick']) <= 30]
        assert len(near) == 1, (ds, ordinal)
        c.update(xy=xy, event=event, shot=near[0]['shot'], actual=near[0]['actual'],
                 label_source=near[0]['label_source'], ordinal=ordinal)
        cases.append(c)

data9 = ROOT/'docs/data/room_demo9_review'
captures9 = json.loads((ROOT/'outputs/room_demo9_review/current_inputs.json').read_text(encoding='utf8'))
events9 = json.loads((data9/'events.json').read_text(encoding='utf8'))
rows9 = json.loads((data9/'report.json').read_text(encoding='utf8'))['rows']
for event, row in zip(events9, rows9):
    matches = [c for c in captures9 if c['anchor'] == event['anchor_tick']
               and c['start'] == event['start_tick'] and c['end'] == event['end_tick']
               and abs(c['result']['predictions']['cnn'].get('made_score', -1)-event['predictions']['cnn']['made_score']) < 1e-6]
    assert matches
    c = matches[-1].copy()
    c.update(dataset='demo9', xy=np.array(c['xy']), points=c['recovery_points'], event=event,
             shot=row['shot'], ordinal=row['shot'], actual=row['actual'], label_source=row['label_source'])
    cases.append(c)

variants = [dict(name='current', kind='current')]
for pre, post in [(.30,.35),(.40,.45),(.50,.50),(.40,.65)]:
    variants.append(dict(name=f'window_{pre:.2f}_{post:.2f}', kind='window', pre=pre, post=post))
for extent in [1.5, 2.0]:
    variants.append(dict(name=f'basket_exit_{extent:.1f}', kind='exit', extent=extent))
    variants.append(dict(name=f'mask_after_exit_{extent:.1f}', kind='mask_exit', extent=extent))
for axis in ['x','y']:
    for delta in [-.10,-.05,.05,.10]:
        variants.append(dict(name=f'rim_{axis}_{delta:+.2f}', kind='rim', axis=axis, delta=delta))
for scale in [.85,1.15]:
    variants.append(dict(name=f'rim_width_{scale:.2f}', kind='width', scale=scale))

rows = []; baseline_inputs = []
for c in cases:
    xy=c['xy']; start=c['start']; end=c['end']; h=np.array(c['hoop']); anchor=c['anchor']
    raw, info = prepare_cnn_room_input(models.sampler, xy, start, end, h, anchor, c['points'])
    baseline = score_room_input(models, xy, start, end, h, anchor, c['points'], 'cnn')['predictions']['cnn']
    expected=c['event']['predictions']['cnn']
    assert baseline['predicted'] == expected['predicted'], (c['dataset'],c['shot'])
    if 'made_score' in expected: assert abs(baseline['made_score']-expected['made_score']) < 1e-6
    filled=xy.copy(); recovery={int(t):(x,y) for t,x,y in c['points']}
    for tick in info['recovered_ticks']:filled[tick-start]=recovery[tick]
    width=h[2]-h[0]; cx=(h[0]+h[2])/2
    unique=np.flatnonzero(np.isfinite(filled).all(axis=1))+start
    for v in variants:
        trial=None; status='evaluated'; frames=np.array(info.get('sampled_ticks',[])); hoop=h.copy()
        # Preserve existing abstentions. This experiment does not relax evidence gates.
        if baseline['predicted']=='unknown': status='existing_unknown_preserved'
        elif v['kind']=='current':trial=raw.copy()
        elif v['kind']=='mask_exit':
            # Control for resampling: discard later measurements while keeping
            # the current tick grid and velocity scale exactly as recorded.
            departure=[int(t) for t in unique if anchor<t<=max(frames) and
                (filled[t-start,1]>h[1]+v['extent']*width or abs(filled[t-start,0]-cx)>v['extent']*width)]
            masked=filled.copy()
            if departure:masked[departure[0]-start:]=np.nan
            seen=np.unique(frames[np.isfinite(masked[frames-start]).all(axis=1)])
            if len(seen)<16 or sum(seen<anchor)<3 or sum(seen>anchor)<3:
                trial=raw.copy();status='coverage_fallback'
            else:
                trial=models.sampler.trajectory_features(masked,start,frames,hoop)
                trial[:,2:4]*=info['time_scale']
        elif v['kind'] in ['rim','width']:
            if v['kind']=='rim':
                indices=[0,2] if v['axis']=='x' else [1,3]
                hoop[indices]+=v['delta']*width
            else:
                hoop[0]=cx-width*v['scale']/2;hoop[2]=cx+width*v['scale']/2
            # Isolate normalisation sensitivity: preserve the exact sampled ticks.
            trial=models.sampler.trajectory_features(filled,start,frames,hoop)
            trial[:,2:4]*=info['time_scale']
        else:
            first=max(start,anchor-round(v.get('pre',.5)*30))
            last=min(end,anchor+round(v.get('post',.65)*30))
            if v['kind']=='exit':
                departure=[int(t) for t in unique if anchor<t<=last and
                    (filled[t-start,1]>h[1]+v['extent']*width or abs(filled[t-start,0]-cx)>v['extent']*width)]
                if departure:last=departure[0]-1
            frames=np.linspace(first,last,32).astype(int)
            for j,tick in enumerate(frames):
                nearest=unique[np.argmin(abs(unique-tick))]
                if abs(nearest-tick)<=1 and first<=nearest<=last:frames[j]=nearest
            seen=np.unique(frames[np.isfinite(filled[frames-start]).all(axis=1)])
            # Do not substitute a poorly observed narrow view. The fallback is
            # selected solely from observation coverage, never class scores.
            if len(seen)<16 or sum(seen<anchor)<3 or sum(seen>anchor)<3:
                trial=raw.copy();status='coverage_fallback'
            else:
                trial=models.sampler.trajectory_features(filled,start,frames,hoop)
                trial[:,2:4]*=(last-first)/60
        score=baseline.get('made_score'); pred=baseline['predicted']
        if trial is not None:
            reflected=trial.copy();reflected[:,[0,2]]*=-1
            predictions=models.cnn.predict(np.stack([trial,reflected]))
            score=float(np.mean([p['made_score'] for p in predictions]));pred='made' if score>=.5 else 'missed'
        rows.append(dict(dataset=c['dataset'],shot=c['shot'],ordinal=c['ordinal'],actual=c['actual'],
            label_source=c['label_source'],variant=v['name'],status=status,predicted=pred,made_score=score,
            baseline=baseline['predicted'],baseline_score=baseline.get('made_score')))
    baseline_inputs.append(dict(dataset=c['dataset'],shot=c['shot'],anchor=anchor,observed=info['observed']))

# Follow-up diagnostics: average symmetric perturbations rather than choosing
# the direction that happens to fix a labelled example. Scores remain uncalibrated.
averages = {
    'average_current_and_windows': ['current']+[v['name'] for v in variants if v['kind']=='window'],
    'average_symmetric_rim': ['current']+[v['name'] for v in variants if v['kind']=='rim'],
    'average_symmetric_width': ['current']+[v['name'] for v in variants if v['kind']=='width'],
}
for name, members in averages.items():
    for c in cases:
        rr=[r for r in rows if r['dataset']==c['dataset'] and r['ordinal']==c['ordinal'] and r['variant'] in members]
        assert len(rr)==len(members)
        row=next(r for r in rr if r['variant']=='current').copy()
        row.update(variant=name,status='averaged_inputs')
        if row['baseline']!='unknown':
            row['made_score']=float(np.mean([r['made_score'] for r in rr]))
            row['predicted']='made' if row['made_score']>=.5 else 'missed'
        rows.append(row)
    variants.append(dict(name=name,kind='average',members=members))

summaries=[]
for v in variants:
    rr=[r for r in rows if r['variant']==v['name']]; labelled=[r for r in rr if r['actual'] is not None]
    def ident(r):return f"{r['dataset']}:{r['shot']}"
    lost=[ident(r) for r in labelled if r['baseline']==r['actual']!=r['predicted']]
    gained=[ident(r) for r in labelled if r['predicted']==r['actual']!=r['baseline']]
    summaries.append(dict(variant=v['name'],correct=sum(r['predicted']==r['actual'] for r in labelled),n=len(labelled),
        demo9_correct=sum(r['predicted']==r['actual'] for r in labelled if r['dataset']=='demo9'),
        lost=lost,gained=gained,unlabelled_changes=[ident(r) for r in rr if r['actual'] is None and r['predicted']!=r['baseline']],
        coverage_fallbacks=sum(r['status']=='coverage_fallback' for r in rr),no_reviewed_loss_and_some_gain=not lost and bool(gained)))
    print(summaries[-1],flush=True)
for name,digest in frozen.items():assert hashlib.sha256((PKG/name).read_bytes()).hexdigest()==digest
report=dict(variants=variants,summaries=summaries,rows=rows,events=len(cases),baseline_reproduced=True,
    frozen_sha256=frozen,limits=['Offline rescoring of retained events, not a new detector or proposal test.',
    'Rim perturbations test normalisation sensitivity at fixed input ticks, not measured calibration corrections.',
    'Repeatedly reviewed development footage; improvements here are not independent-test estimates.'])
(OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
