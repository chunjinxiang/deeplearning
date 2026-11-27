"""Frozen, source-verified 180-second shooting replay using the upload adapter.

The label file is used only for evaluation, never to propose, track or score shots.
Pose and court are disabled. No deployment code, models or labels are modified.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(root))
    (out/'runtime').mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(out/'runtime'));os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib'))
    import cv2, torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from app.live.service import DashboardLiveService
    from app.live.regions import ShootingRegions
    from courtvision.core import Detection
    from courtvision.uploads.media import frames
    from courtvision.uploads.pipeline import TrainingGrid
    from courtvision.uploads.evaluation import evaluate
    from courtvision.trajectory_classifier import normalize_from_training
    source=root/'videos/practice_session_02_camera_a_test_375_555_cfr30.mp4'
    label_path=root/'data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv'
    lineage=json.loads((root/'data/shooting_workflow_smoke_v1/source_lineage_v1.json').read_text())
    assert sha(source)==lineage['reviewed_source_sha256'],'Source differs from reviewed lineage'
    assert sha(label_path)==lineage['label_sha256'],'Labels changed since the source audit'
    original_labels=list(csv.DictReader(label_path.open()))
    assert len(original_labels)==21 and {r['video_id'] for r in original_labels}=={source.name}
    assert len({r['shot_id'] for r in original_labels})==21
    assert all(r['needs_review']=='False' and 0<=int(r['start_frame'])<int(r['end_frame'])<5400 for r in original_labels)
    assert sum(r['outcome']=='made' for r in original_labels)==4
    labels=[dict(id=r['shot_id'],start_seconds=int(r['start_frame'])/30,end_seconds=int(r['end_frame'])/30,outcome=r['outcome']) for r in original_labels]
    cap=cv2.VideoCapture(str(source));width=int(cap.get(3));height=int(cap.get(4));fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    assert (width,height,n)==(3840,2160,5400) and abs(fps-30)<1e-6
    manifest=json.loads((root/'deploy/assets/ASSETS_MANIFEST.json').read_text())
    protected={r['path']:sha(root/r['path']) for r in manifest['files']}
    production=['live-demo/engine.py','courtvision/live_recovery.py','courtvision/uploads/pipeline.py','courtvision/core.py','app/live/regions.py']
    protected.update({p:sha(root/p) for p in production})
    protected[label_path.relative_to(root).as_posix()]=sha(label_path)
    dump(out/'protected_before.json',protected)
    # Pre-declared class examples, chosen from labels before model inference.
    cap=cv2.VideoCapture(str(source))
    for kind,chosen in [('made',[r for r in original_labels if r['outcome']=='made']),('missed',[r for r in original_labels if r['outcome']=='missed'][:4])]:
        if (out/f'verified_{kind}_examples.png').exists():continue
        fig,axs=plt.subplots(len(chosen),8,figsize=(18,3*len(chosen)))
        for axrow,row in zip(axs,chosen):
            start,end=int(row['start_frame']),int(row['end_frame'])
            for ax,tick in zip(axrow,np.linspace(start,max(start,end+16),8).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(tick));ok,im=cap.read();assert ok
                ax.imshow(cv2.cvtColor(im[180:1700,840:2100],cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(f"#{row['shot_id']} | {tick/30:.2f}s",fontsize=9)
        fig.suptitle(f'Source verification: prior reviewed {kind} attempts (not prediction labels)',fontsize=14)
        fig.tight_layout();fig.savefig(out/f'verified_{kind}_examples.png',dpi=110);plt.close(fig)
    cap.release()
    protocol=dict(source=source.relative_to(root).as_posix(),source_sha256=sha(source),label_file=label_path.relative_to(root).as_posix(),label_sha256=sha(label_path),
                  width=width,height=height,fps=fps,frames=n,seconds=n/fps,reviewed_made=4,reviewed_missed=17,
                  label_source_counts={s:sum(r['label_source']==s for r in original_labels) for s in {r['label_source'] for r in original_labels}},
                  sample_parent_lineage='data/shooting_workflow_smoke_v1/source_lineage_v1.json',
                  detector_device='cpu',detector_image_size=960,detector_confidence=.1,
                  basket=[1230,690,1485,870],shooting=[0,0,width,height],
                  geometry='Same sample basket rectangle scaled by 3 to native 4K pixels, no label-based tuning.',
                  sampling='Every decoded source frame; unchanged nearest real observation per 30 Hz bin.',
                  scope='Previously evaluated same-visit development replay, not new independent test. Shooting only; pose/court disabled.')
    dump(out/'protocol.json',protocol)
    print('Verified 180-second source: 5400 frames, 4 made + 17 missed labels. Starting frozen CPU inference.',flush=True)
    models,Session=DashboardLiveService('cpu')._load()
    contract={**protocol,'detector_sha256':sha(root/'live-demo/assets/best_custom_v2.pt')}
    cache=out/'detections.jsonl';cache_info=out/'cache.json'
    if cache.exists():
        cached=json.loads(cache_info.read_text());assert cached['contract']==contract and sha(cache)==cached['sha256']
        detector_seconds=cached['detector_seconds']
    else:
        start=time.monotonic();partial=out/'detections.partial.jsonl';count=0
        with partial.open('w') as f:
            for row in frames(source):
                assert abs(row['seconds']-row['index']/30)<1e-6 and row['rotation']==0 and row['image'].shape[:2]==(height,width)
                ds=models.detector.predict(row['image'])
                f.write(json.dumps(dict(frame=row['index'],seconds=row['seconds'],detections=[dict(label=d.label,confidence=d.confidence,xyxy=d.xyxy) for d in ds]))+'\n')
                count+=1
                if count%300==0:print(f'Detection {count}/5400 | {time.monotonic()-start:.1f}s',flush=True)
        assert count==5400;partial.replace(cache);detector_seconds=time.monotonic()-start
        dump(cache_info,dict(contract=contract,sha256=sha(cache),detector_seconds=detector_seconds))
    region=ShootingRegions(True);region.frame_id=0;region.shape=(height,width)
    region.configure(dict(frame_id=0,confirmed=True,basket=protocol['basket'],shooting=protocol['shooting']))
    sessions={m:Session(models,width,m) for m in ['gru','cnn']}
    direct=Session(models,width,'gru')
    grids={m:TrainingGrid(s.update_detections) for m,s in sessions.items()}
    rejected={x:0 for x in ['ball','hoop','player']};start=time.monotonic()
    with cache.open() as f:
        for line in f:
            row=json.loads(line);ds=region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in row['detections']])
            for k in rejected:rejected[k]+=region.rejected[k]
            for grid in grids.values():grid.add(row['seconds'],ds)
            direct.update_detections(ds,row['seconds'])
    for g in grids.values():g.flush()
    direct.finish();all_events={};metrics={};tables=[];arrays={};unknown_reasons={}
    for model,session in sessions.items():
        result=session.finish();events=sorted(session.recovery.events,key=lambda e:e['start_tick']);all_events[model]=events
        if model=='gru':assert events==sorted(direct.recovery.events,key=lambda e:e['start_tick'])
        records=[]
        for e in events:
            a,b=e['start_tick'],e['end_tick'];xy=np.full((b-a+1,2),np.nan)
            for t,x,y in e['positions']:xy[t-a]=[x,y]
            sampled,anchor,_=models.sampler.sample_basket_window(xy,a,b,e['hoop'],30,.75,1.25)
            raw=models.sampler.trajectory_features(xy,a,sampled,e['hoop'])
            key=f"{model}_{e['event_id']}";arrays[key+'_raw']=raw;arrays[key+'_frames']=sampled
            arrays[key+'_normalized']=normalize_from_training(raw[None],*models.classifiers[model].members[0][1:]).numpy()[0]
            prediction=e['predictions'][model];outcome=prediction['predicted'] if e['ending_complete'] else 'unknown'
            neural_score=models.classifiers[model].predict(raw[None])[0]['made_score']
            score=neural_score if outcome!='unknown' else None
            records.append(dict(shot_id=str(e['event_id']),shooting=dict(outcome=outcome,attempt_start_seconds=a/30,attempt_end_seconds=b/30),
                                playback=dict(start_seconds=a/30,end_seconds=b/30),pose=dict(consistency_score=None),court=dict(xy=None),
                                anchor_seconds=anchor/30,reason=prediction['reason'] if e['ending_complete'] else 'incomplete_recording_end',
                                observed=int(raw[:,4].sum()),made_score=score,ending_complete=e['ending_complete'],
                                pre_upload_outcome=prediction['predicted'],pre_upload_made_score=neural_score,
                                terminal=e['terminal'],post_anchor_ticks=b-anchor,required_post_anchor_ticks=round(1.25*30)))
        evaluated=evaluate(labels,records);matched={r['label_id']:r for r in evaluated['matches']};by_id={r['shot_id']:r for r in records}
        for label in labels:
            match=matched.get(label['id']);record=by_id[match['shot_id']] if match else None
            tables.append(dict(model=model,label_id=int(label['id']),actual=label['outcome'],predicted=match['predicted'] if match else 'not_detected',
                correct=bool(match and match['predicted']==label['outcome']),event_id=int(match['shot_id']) if match else None,
                start_seconds=label['start_seconds'],end_seconds=label['end_seconds'],
                anchor_seconds=record['anchor_seconds'] if record else None,
                anchor_in_review=bool(record and label['start_seconds']<=record['anchor_seconds']<=label['end_seconds']),
                observed=record['observed'] if record else 0,made_score=record['made_score'] if record else None,
                reason=record['reason'] if record else 'no_matching_proposal',
                pre_upload_outcome=record['pre_upload_outcome'] if record else 'not_detected',
                pre_upload_made_score=record['pre_upload_made_score'] if record else None,
                terminal=record['terminal'] if record else None,
                post_anchor_ticks=record['post_anchor_ticks'] if record else None,
                required_post_anchor_ticks=record['required_post_anchor_ticks'] if record else None))
        own=[r for r in tables if r['model']==model]
        recalls={label:sum(r['correct'] for r in own if r['actual']==label)/sum(r['actual']==label for r in own) for label in ['made','missed']}
        resolved=[r for r in own if r['predicted'] in ['made','missed']]
        conditional={label:sum(r['correct'] for r in resolved if r['actual']==label)/sum(r['actual']==label for r in resolved) if any(r['actual']==label for r in resolved) else None for label in ['made','missed']}
        extra=[r for r in records if r['shot_id'] not in {m['shot_id'] for m in evaluated['matches']}]
        evaluated.update(all_label_accuracy=sum(r['correct'] for r in own)/len(labels),all_label_balanced_accuracy=sum(recalls.values())/2,
            made_recall=recalls['made'],missed_recall=recalls['missed'],conditional_recalls=conditional,
            conditional_balanced_accuracy=sum(conditional.values())/2 if all(x is not None for x in conditional.values()) else None,
            correct_makes=sum(r['correct'] and r['actual']=='made' for r in own),correct_misses=sum(r['correct'] and r['actual']=='missed' for r in own),
            extras=extra,records=records,anchor_outside_review_ids=[r['label_id'] for r in own if r['event_id'] is not None and not r['anchor_in_review']],
            boundary_guarded_correct=sum(r['correct'] and r['anchor_in_review'] for r in own),
            pre_upload_correct=sum(r['pre_upload_outcome']==r['actual'] for r in own),
            upload_changed_outcome_ids=[r['label_id'] for r in own if r['predicted']!=r['pre_upload_outcome']])
        metrics[model]=evaluated
    replay_seconds=time.monotonic()-start
    base_fields=['event_id','start_tick','end_tick','anchor_tick','hoop','positions','source','terminal','ending_complete']
    assert [{k:e[k] for k in base_fields} for e in all_events['gru']]==[{k:e[k] for k in base_fields} for e in all_events['cnn']]
    for e in all_events['gru']:
        assert np.array_equal(arrays[f"gru_{e['event_id']}_raw"],arrays[f"cnn_{e['event_id']}_raw"])
    assert all(sha(root/p)==h for p,h in protected.items())
    np.savez_compressed(out/'model_inputs.npz',**arrays);dump(out/'events.json',all_events)
    with (out/'per_shot.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=tables[0].keys());writer.writeheader();writer.writerows(tables)
    summary=dict(protocol=protocol,labels=original_labels,metrics=metrics,per_shot=tables,
                 detector_seconds=detector_seconds,replay_seconds=replay_seconds,region_rejections=rejected,
                 shared_proposals_and_raw_inputs_exact=True,upload_direct_gru_events_exact=True,
                 protected_files=len(protected),changed_protected_files=[],
                 baseline=dict(name='Always missed (assumes all reviewed attempts known)',correct=17,n=21,accuracy=17/21,balanced_accuracy=.5,made_recall=0,missed_recall=1),
                 limitations=['Previously seen same-visit footage; not independent or miniature-hoop validation.',
                    'Four makes only: one outcome changes made recall by 25 percentage points.',
                    'Labels are prior assisted reviews with three user-confirmed misses, not a new blind dual-annotator audit.',
                    'Measured CPU detector/replay times are not end-to-end app, pose, court, Mac or browser timings.',
                    'Positive-overlap matching is outcome-blind. Boundary sensitivity and unmatched predictions are reported separately.'])
    dump(out/'report.json',summary)
    print(json.dumps({m:{k:v for k,v in r.items() if k not in ['records','extras','matches']} for m,r in metrics.items()},indent=2),flush=True)

if __name__=='__main__':main()
