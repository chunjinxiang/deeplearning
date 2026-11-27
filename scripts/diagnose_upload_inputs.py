"""Read-only model diagnosis: same frames, two adapters, saved raw model inputs.

Run from a compatible project environment. Writes only the declared output folder.
No labels are used by inference; reference labels are joined after replay.
"""
from pathlib import Path
import argparse, json, hashlib, csv, os, sys, time
import numpy as np

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args(); root=args.root.resolve(); out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(root))
    os.environ.setdefault('YOLO_CONFIG_DIR',str(out/'runtime'))
    os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib'))
    import cv2, torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from app.live.service import DashboardLiveService
    from app.live.regions import ShootingRegions
    from courtvision.core import Detection
    from courtvision.uploads.media import frames
    from courtvision.uploads.pipeline import TrainingGrid
    from courtvision.trajectory_classifier import normalize_from_training
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    protected=json.loads((root/'deploy/assets/ASSETS_MANIFEST.json').read_text())['files']
    before={e['path']:sha(root/e['path']) for e in protected}
    source=root/'live-demo/assets/sample.mp4'
    models,Session=DashboardLiveService('cpu')._load()
    region=ShootingRegions(True); region.frame_id=0;region.shape=(720,1280)
    region.configure(dict(frame_id=0,confirmed=True,basket=[410,230,495,290],shooting=[0,0,1280,720]))
    cache=out/'detector_observations.jsonl'
    cache_contract=dict(source_sha256=sha(source),detector_sha256=sha(root/'live-demo/assets/best_custom_v2.pt'),
                        device='cpu',confidence=.1,image_size=960,jpeg_quality=90)
    if cache.exists():
        assert json.loads((out/'detector_contract.json').read_text())==cache_contract, 'Cache/source contract changed; use a new output folder.'
    pixel_diffs=[]; rotations=[]
    if not cache.exists():
        cap=cv2.VideoCapture(str(source)); started=time.monotonic()
        with cache.open('w') as f:
            for row in frames(source):
                im=row['image']; ok,cvim=cap.read(); assert ok
                pixel_diffs.append(int(np.max(np.abs(im.astype(int)-cvim.astype(int)))))
                rotations.append(row['rotation'])
                _,jpg=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,90])
                compressed=cv2.imdecode(jpg,cv2.IMREAD_COLOR)
                item={'tick':row['index'],'seconds':row['seconds']}
                for name,image in [('native',im),('jpeg90',compressed)]:
                    ds=models.detector.predict(image)
                    item[name]=[dict(label=d.label,confidence=d.confidence,xyxy=d.xyxy) for d in ds]
                f.write(json.dumps(item)+'\n')
                if row['index']%100==0: print('Detected',row['index'],'/600',round(time.monotonic()-started,1),'s',flush=True)
        cap.release()
        (out/'decoder_check.json').write_text(json.dumps(dict(max_pixel_difference=max(pixel_diffs),rotations=sorted(set(rotations)),frames=len(pixel_diffs))))
        (out/'detector_contract.json').write_text(json.dumps(cache_contract,indent=2))
    rows=[json.loads(x) for x in cache.read_text().splitlines()]
    assert len(rows)==600
    runs={}; feature_arrays={}; detail_rows=[]
    def replay(name, observations, use_grid, use_regions):
        sessions={m:Session(models,1280,m) for m in ('gru','cnn')}
        grids={m:TrainingGrid(s.update_detections) for m,s in sessions.items()}
        rejected={'ball':0,'hoop':0,'player':0}
        for seconds,ds in observations:
            if use_regions:
                ds=region.filter(ds)
                for k in rejected: rejected[k]+=region.rejected[k]
            for m,s in sessions.items():
                if use_grid: grids[m].add(seconds,ds)
                else:s.update_detections(ds,seconds)
        if use_grid:
            for g in grids.values():g.flush()
        runs[name]={'frames':len(observations),'region_rejections':rejected,'models':{}}
        for model,s in sessions.items():
            final=s.finish(); evs=sorted(s.recovery.events,key=lambda e:e['start_tick'])
            runs[name]['models'][model]={'final':final['events'],'events':evs}
            for i,e in enumerate(evs,1):
                a,b=e['start_tick'],e['end_tick'];xy=np.full((b-a+1,2),np.nan)
                for t,x,y in e['positions']:xy[t-a]=[x,y]
                sampled,anchor,_=models.sampler.sample_basket_window(xy,a,b,e['hoop'],30,.75,1.25)
                raw=models.sampler.trajectory_features(xy,a,sampled,e['hoop'])
                normalized=normalize_from_training(raw[None],*models.classifiers[model].members[0][1:]).numpy()[0]
                key=f'{name}_{model}_{i}'
                feature_arrays[key+'_raw']=raw; feature_arrays[key+'_normalized']=normalized
                feature_arrays[key+'_frames']=sampled; feature_arrays[key+'_xy']=xy
                pred=models.classifiers[model].predict(raw[None])[0]
                detail_rows.append(dict(pipeline=name,model=model,shot=i,start_tick=a,end_tick=b,anchor=anchor,
                    observed=int(raw[:,4].sum()),tracked=len(e['positions']),ending_complete=e['ending_complete'],
                    outcome=e['predictions'][model]['predicted'],made_score=pred['made_score'],
                    raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    def observations(which):
        return [(r['seconds'],[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r[which]]) for r in rows]
    replay('upload_native',observations('native'),True,True)
    replay('existing_same_detections',observations('native'),False,True)
    replay('existing_no_regions',observations('native'),False,False)
    replay('browser_jpeg90_full_rate',observations('jpeg90'),False,True)
    historical=root/'outputs/live_shooter_matching_v2/final_gru_checked/capture.json'
    if historical.exists():
        h=json.loads(historical.read_text())
        obs=[(r['time'],[Detection(d['label'],d['conf'],tuple(d['xyxy'])) for d in r['detections']]) for r in h['rows']]
        replay('historical_browser_cadence',obs,False,True)
    parity=[]
    for model in ('gru','cnn'):
        left=runs['upload_native']['models'][model];right=runs['existing_same_detections']['models'][model]
        assert left==right,'Adapter changed events on identical detections'
        for i in range(1,len(left['events'])+1):
            a=f'upload_native_{model}_{i}';b=f'existing_same_detections_{model}_{i}'
            equal={k:bool(np.array_equal(feature_arrays[a+'_'+k],feature_arrays[b+'_'+k],equal_nan=True)) for k in ['raw','normalized','frames','xy']}
            assert all(equal.values())
            parity.append(dict(model=model,shot=i,**equal))
    np.savez_compressed(out/'model_inputs.npz',**feature_arrays)
    (out/'replays.json').write_text(json.dumps(runs,indent=2))
    with (out/'prediction_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=detail_rows[0].keys());w.writeheader();w.writerows(detail_rows)
    label_path=root/'data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv'
    labels=[r for r in csv.DictReader(label_path.open()) if int(r['start_frame'])<600]
    assert len(labels)==3 and all(r['video_id']=='practice_session_02_camera_a_test_375_555_cfr30.mp4' for r in labels)
    # Label-independent video-lineage check against both candidate source recordings.
    candidates={'packaged sample':source,'actual source':root/'videos/practice_session_02_camera_a_test_375_555_cfr30.mp4',
                'incorrect label source':root/'videos/practice_session_01_camera_a_first_330s.mov'}
    lineage=[];image_rows={}
    for name,path in candidates.items():
        cap=cv2.VideoCapture(str(path)); images=[]
        for t in [0,2.8,10,18]:
            cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read();assert ok
            images.append(cv2.resize(im,(640,360)))
        cap.release();image_rows[name]=images
    for name,images in image_rows.items():
        errors=[float(np.abs(im.astype(float)-ref.astype(float)).mean()) for im,ref in zip(images,image_rows['packaged sample'])]
        lineage.append({'source':name,'mean_absolute_pixel_errors_at_0_2p8_10_18s':errors})
    fig,axs=plt.subplots(3,3,figsize=(14,9))
    for axrow,(name,images) in zip(axs,image_rows.items()):
        for ax,im,t in zip(axrow,images,[0,2.8,10]):
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_title(f'{name} | {t}s');ax.axis('off')
    fig.suptitle('Source audit: the sample is recording 02, not recording 01',fontsize=15)
    fig.tight_layout();fig.savefig(out/'source_identity.png',dpi=135);plt.close(fig)
    # Compare actual measured trajectories and model features, without fabricated points.
    variants=['upload_native','existing_same_detections','browser_jpeg90_full_rate']
    if 'historical_browser_cadence' in runs:variants.append('historical_browser_cadence')
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    for j in range(2):
        for name in variants:
            e=runs[name]['models']['gru']['events'][j];p=np.array(e['positions']);h=e['hoop'];w=h[2]-h[0]
            x=(p[:,1]-(h[0]+h[2])/2)/w;y=(p[:,2]-h[1])/w
            axs[j,0].plot(x,y,'.-',alpha=.65,label=name,markersize=3)
            raw=feature_arrays[f'{name}_gru_{j+1}_raw'];ts=feature_arrays[f'{name}_gru_{j+1}_frames']/30
            vals=np.where(raw[:,4]>0,raw[:,1],np.nan)
            axs[j,1].plot(ts,vals,'.-',alpha=.7,label=name,markersize=4)
        axs[j,0].plot([-.5,.5],[0,0],'k-',lw=3,label='rim-top proxy')
        axs[j,0].invert_yaxis();axs[j,0].set(xlabel='x / hoop width',ylabel='y / hoop width',title=f'Sample shot {j+1}: measured track (reviewed miss)')
        axs[j,1].invert_yaxis();axs[j,1].set(xlabel='sample time (s)',ylabel='model input y / hoop width',title=f'Shot {j+1}: 32 sampled observations (gaps stay missing)')
    axs[0,0].legend(fontsize=7);axs[0,1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'tracks_and_inputs.png',dpi=135);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    for j in range(2):
        a=feature_arrays[f'upload_native_gru_{j+1}_raw'];b=feature_arrays[f'existing_same_detections_gru_{j+1}_raw']
        for ax,mat,title in [(axs[j,0],a.T,'Upload raw input'),(axs[j,1],(a-b).T,'Upload minus existing: exactly zero')]:
            im=ax.imshow(mat,aspect='auto',cmap='coolwarm',vmin=-3,vmax=3);ax.set_yticks(range(6),['x','y','dx','dy','valid','observed']);ax.set_xlabel('Sequence step');ax.set_title(f'Shot {j+1}: {title}')
    fig.tight_layout();fig.savefig(out/'input_parity.png',dpi=135);plt.close(fig)
    # Visual ending evidence at full frame timestamps, shown with spatial context.
    fig,axs=plt.subplots(2,6,figsize=(17,6))
    cap=cv2.VideoCapture(str(source))
    for j in range(2):
        e=runs['upload_native']['models']['gru']['events'][j];anchor=e['anchor_tick'];h=e['hoop']
        for ax,delta in zip(axs[j],[-8,0,8,16,28,40]):
            tick=anchor+delta;cap.set(cv2.CAP_PROP_POS_FRAMES,tick);ok,im=cap.read();assert ok
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_xlim(220,760);ax.set_ylim(600,20)
            ps=[p for p in e['positions'] if p[0]==tick]
            if ps:ax.scatter(ps[0][1],ps[0][2],s=100,facecolors='none',edgecolors='cyan')
            ax.set_title(f'Shot {j+1} | {tick/30:.2f}s');ax.axis('off')
    cap.release();fig.suptitle('Ending evidence: cyan marks actual tracked detections, when present');fig.tight_layout();fig.savefig(out/'ending_evidence.png',dpi=140);plt.close(fig)
    changed=[p for p,h in before.items() if sha(root/p)!=h];assert not changed
    report=dict(source='live-demo/assets/sample.mp4',source_sha256=sha(source),
        actual_parent='videos/practice_session_02_camera_a_test_375_555_cfr30.mp4',
        source_labels=str(label_path.relative_to(root)).replace('\\','/'),label_sha256=sha(label_path),labels=labels,
        source_lineage=lineage,decoder=json.loads((out/'decoder_check.json').read_text()),
        parity=parity,comparisons=detail_rows,protected_assets=len(before),changed_assets=changed,
        caveats=['Previously evaluated development footage, not an independent test.',
        'Shots 1 and 2 have assisted visual-review labels; shot 3 has prior user confirmation but ends after this 20-second excerpt.',
        'No completed teammate run evidence.sqlite was present locally; native upload detector/scorer path reproduced from source code on CPU.',
        'JPEG90 is a controlled proxy for browser encoding; historical browser cadence is a different, non-controlled capture.',
        'Pose and court inference were not rerun; this diagnoses shooting inputs only.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'predictions':detail_rows,'parity':parity,'source_lineage':lineage},indent=2),flush=True)

if __name__=='__main__': main()
