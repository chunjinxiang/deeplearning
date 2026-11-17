"""Build and execute the source-audited upload evaluation notebook.

Read the saved CPU diagnosis; never train or run detector inference here.
Reproduce observations first with scripts/diagnose_upload_inputs.py.
"""
import os, sys
from pathlib import Path

def main():
    import nbformat as nbf
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    root=Path(__file__).resolve().parents[1]
    evidence=root/'docs/upload_validation/input_diagnosis_v1'
    assert (evidence/'report.json').is_file(), 'Restore saved diagnosis evidence or reproduce the diagnosis first.'
    md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
    nb=nbf.v4.new_notebook()
    nb.metadata.update(kernelspec=dict(name='python3',display_name='Python 3',language='python'))
    nb.cells=[
        md('''# Uploaded-video evaluation — source audit and input comparison

**Main finding (17 November 2026): the original upload evaluation paired the sample with labels from the wrong recording.** The two completed shots are reviewed **misses**, not makes. The frozen GRU and CNN both predict missed for them. The third shot is incomplete in this excerpt and remains unknown.

This notebook shows how we checked the video identity, compared ball tracks and model inputs, and corrected the interpretation. We did not retrain models, change runtime thresholds or replace saved predictions. This is previously evaluated development footage, not a new test or proof of general accuracy.

The original executed notebook is preserved in `archive/notebooks/integration/upload_workflow_evaluation_pre_lineage_audit.ipynb`. Its original `docs/upload_validation/reviewed_sample.json` remains unchanged as historical evidence; its label-based accuracy claims are withdrawn. The original source-label CSVs were not edited.

After a kernel restart, run **cell 2**, then the remaining code cells in order. These cells read small saved evidence files and draw figures; no inference or training is launched.'''),
        code('''from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'courtvision').is_dir())
EVIDENCE = ROOT/'docs/upload_validation/input_diagnosis_v1'
audit = json.loads((EVIDENCE/'report.json').read_text())
lineage = json.loads((ROOT/'data/shooting_workflow_smoke_v1/source_lineage_v1.json').read_text())
assert audit['source_sha256'] == lineage['sample_sha256']
assert audit['label_sha256'] == lineage['label_sha256']
sample = ROOT/audit['source']
if sample.exists():
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == audit['source_sha256'], 'Sample bytes changed.'
assert hashlib.sha256((ROOT/audit['source_labels']).read_bytes()).hexdigest() == audit['label_sha256'], 'Labels changed; review lineage again.'
inputs = np.load(EVIDENCE/'model_inputs.npz')
replays = json.loads((EVIDENCE/'replays.json').read_text())
comparison = pd.DataFrame(audit['comparisons'])
print('Frozen assets checked:', audit['protected_assets'], '| Changed:', audit['changed_assets'])
print('Sample:', audit['source'])
print('Actual source:', audit['actual_parent'])
print('Matching reviewed labels:', audit['source_labels'])'''),
        md('''## 1. Check the data before explaining a model failure

**Why:** a correct prediction looks wrong if we attach another video's label. Matching shot numbers or similar timestamps does not establish that two clips show the same action.

The retained clip-creation script identifies recording 02's 375–555 second segment as the parent of the 20-second smoke clip. The packaging script then resizes that smoke clip to 720p. The actual source and sample below show the same players and ball action; recording 01 at the same timestamps does not. Source hashes, extraction instructions and matching label provenance are saved in `source_lineage_v1.json`.

**Observed:** the previously attached CSV was for recording 01 (made, made, missed). The matching recording 02 review lists missed, missed, missed. Labels 1–2 were assisted visual reviews; shot 3 has prior user confirmation. We did not change labels to fit predictions.'''),
        code('''labels = pd.DataFrame(audit['labels'])
labels['start_seconds'] = labels['start_frame'].astype(int)/30
labels['end_seconds'] = labels['end_frame'].astype(int)/30
labels['ending_in_20s_sample'] = labels['end_frame'].astype(int) < 600
display(labels[['shot_id','video_id','outcome','start_seconds','end_seconds','ending_in_20s_sample','label_source']])
display(Image(filename=str(EVIDENCE/'source_identity.png')))'''),
        md('''## 2. Reproduce the shooting paths with the weights frozen

**Why:** separate an upload-adapter bug from a detection, tracking or sampling difference.

We decoded all 600 sample frames with the upload decoder and ran the frozen YOLO detector on CPU (`imgsz=960`, confidence 0.1). The upload selection matches the teammate's saved setup. We then replayed the identical detections through the upload's nearest-observation 30 Hz adapter and directly through the existing live session. Both use the same frozen GRU/CNN ensembles and sampler. Pose and court inference were not rerun: they do not supply inputs to these shooting classifiers.

Additional controls remove the region filter or JPEG-encode each frame at quality 90 before detection. A retained browser capture provides a separate 545-frame cadence example. That capture is not a controlled single-variable experiment. The teammate's raw upload-run database was not present locally, so this is a fresh reproduction of the shooting code path, not a claim to have compared unavailable database bytes.'''),
        code('''shown = comparison.copy()
# Uncalibrated neural scores are diagnostic only; an abstention is not a decision.
shown.loc[shown['outcome']=='unknown', 'made_score'] = np.nan
display(shown[['pipeline','model','shot','outcome','made_score','observed','tracked','anchor','ending_complete']].round(4))
print('Upload decoder vs OpenCV: maximum pixel-channel difference =', audit['decoder']['max_pixel_difference'])
print('The decoder pixels were not assumed identical; the adapter isolation reuses exactly the same detections.')
print('All 5 replay conditions retained missed, missed, unknown for both architectures.')'''),
        md('''## 3. Are the ball tracks and neural inputs actually different?

The input has 32 sequence steps and six channels: hoop-relative x/y, horizontal/vertical change per frame, and two observation indicators. Missing observations remain missing. Normalisation uses the checkpoint's training statistics.

**Observed:** on identical detections, both adapters produce exactly the same tracks, selected frame indices, raw features, normalised features and final events for all three attempts. The zero-valued difference plots below are direct array comparisons, not rounded display values. Removing region filtering also leaves these outcomes unchanged.'''),
        code('''display(pd.DataFrame(audit['parity']))
fig,axes = plt.subplots(2,2,figsize=(12,6))
for row,shot in enumerate([1,2]):
    upload = inputs[f'upload_native_gru_{shot}_raw']
    existing = inputs[f'existing_same_detections_gru_{shot}_raw']
    assert np.array_equal(upload, existing)
    for suffix in ['raw','normalized','frames','xy']:
        for model in ['gru','cnn']:
            assert np.array_equal(inputs[f'upload_native_{model}_{shot}_{suffix}'],
                                  inputs[f'existing_same_detections_{model}_{shot}_{suffix}'], equal_nan=True)
    for ax,values,title in [(axes[row,0],upload.T,'Upload input'),
                             (axes[row,1],(upload-existing).T,'Upload − existing (exactly zero)')]:
        ax.imshow(values,aspect='auto',cmap='coolwarm',vmin=-3,vmax=3)
        ax.set_yticks(range(6),['x','y','dx','dy','valid','observed'])
        ax.set_xlabel('Sequence step'); ax.set_title(f'Shot {shot}: {title}')
fig.tight_layout(); plt.show()'''),
        code('''variants = ['upload_native','existing_same_detections','browser_jpeg90_full_rate','historical_browser_cadence']
fig,axes = plt.subplots(2,2,figsize=(13,9))
for row,shot in enumerate([1,2]):
    for name in variants:
        if name not in replays: continue
        event = replays[name]['models']['gru']['events'][shot-1]
        points = np.array(event['positions']); hoop = event['hoop']; width = hoop[2]-hoop[0]
        x=(points[:,1]-(hoop[0]+hoop[2])/2)/width
        y=(points[:,2]-hoop[1])/width
        # Points are measured; connecting lines only aid viewing and are not model observations.
        axes[row,0].plot(x,y,'.-',alpha=.65,markersize=3,label=name)
        raw=inputs[f'{name}_gru_{shot}_raw']; seconds=inputs[f'{name}_gru_{shot}_frames']/30
        axes[row,1].plot(seconds,np.where(raw[:,4]>0,raw[:,1],np.nan),'.-',alpha=.7,label=name)
    axes[row,0].plot([-.5,.5],[0,0],'k-',lw=3)
    axes[row,0].set(xlabel='x / hoop width',ylabel='y / hoop width',title=f'Shot {shot}: actual ball track')
    axes[row,1].set(xlabel='Sample time (s)',ylabel='Input y / hoop width',title=f'Shot {shot}: sampled neural input')
    for ax in axes[row]: ax.invert_yaxis()
axes[0,0].legend(fontsize=7); axes[0,1].legend(fontsize=7)
fig.tight_layout(); plt.show()'''),
        md('''**What I observe:** the matched upload and existing traces lie on top of one another. Browser JPEG conversion slightly changes detections, but neither completed prediction flips. The historical browser capture has 29/32 and 28/32 observed sequence steps, versus 32/32 and 31/32 in the full-rate upload. It still predicts both misses. Thus neither the upload time-grid adapter nor these tested encoding/cadence differences explain the alleged two errors; the label-to-video mismatch does.

This does not prove that every upload, variable-frame-rate recording, miniature ball or sparse live feed works. It only isolates the issue in this sample.'''),
        md('''## 4. Inspect the endings and correct the result interpretation

The cyan circles mark measured ball detections where present. Shot 1 rebounds upward near the basket and then falls away to its right. Shot 2's tracked ball passes beside the basket and bounces on the floor. These views support the pre-existing miss labels. For judgement, watch the complete action rather than relying only on sampled stills; the full 20-second sample is available at `live-demo/assets/sample.mp4`.

The third action's reviewed ending is at frame 639 (21.3 seconds), beyond the sample's last frame 599. Keeping it unknown is appropriate. Do not count that abstention as either a correctly classified miss or a fully observed failed make.'''),
        code('''display(Image(filename=str(EVIDENCE/'ending_evidence.png')))
results=[]
for model in ['gru','cnn']:
    part=comparison[(comparison.pipeline=='upload_native') & (comparison.model==model)].sort_values('shot')
    complete=part[part.shot.isin([1,2])]
    results.append({'model':model.upper(),'fully_visible_reviewed_attempts':2,
                    'correct_complete_outcomes':int((complete.outcome=='missed').sum()),
                    'partial_attempts':1,'unknown_partial_attempts':int((part[part.shot==3].outcome=='unknown').sum()),
                    'made_examples_in_this_sample':0,'balanced_accuracy':'not reported: only misses'})
display(pd.DataFrame(results))
fig,ax=plt.subplots(figsize=(7,3))
ax.bar(['GRU: correct complete','CNN: correct complete'],[2,2],color=['#e87924','#438fbe'])
ax.set_ylim(0,2.5);ax.set_yticks([0,1,2]);ax.set_ylabel('Attempts (out of 2 complete misses)')
ax.set_title('Corrected source labels — no makes tested')
for i in range(2): ax.text(i,2.06,'2 / 2',ha='center')
fig.tight_layout();plt.show()'''),
        md('''## Findings and next step

- The claimed two false misses came from attaching recording 01 labels to a recording 02 excerpt. The historical 0/2 classification result is invalid; it is not evidence that uploading broke the model.
- Fresh frozen-model inference reproduces missed, missed, unknown. With the matching prior reviews, both completed misses are correct and the cut-off third action is unscored. This two-miss sample says nothing about made-shot recall or balanced accuracy.
- The controlled upload/direct-live comparison is exact at track, sampling, raw-input and normalised-input levels. Compression/cadence controls retain these decisions. No model or production tracking change is justified by this case.
- All 32 protected packaged assets match their pre-diagnosis hashes. Original labels and prediction reports remain unchanged. The previously quoted pose/court coverage and timings belong to the teammate's historical run; this shooting diagnosis neither revalidates nor improves them.
- Next use a source-verified longer clip containing **both makes and misses**, with ending context, before reporting outcome accuracy. Keep clip hash, parent recording, trim offset, time base and label file bound together. Verify video identity before comparing labels; never join clips by shot number alone.

Reproduce fresh observations with `python scripts/diagnose_upload_inputs.py --root . --out outputs/upload_input_diagnosis_v1` in the upload environment. Then refresh the compact evidence bundle deliberately before rebuilding this notebook with `python -m scripts.build_upload_evaluation`. Reading/rerunning this notebook does not change any saved model or app result.''')
    ]
    sys.path.insert(0,str(root))
    from scripts.upload_long_clip_notebook import append_long_evaluation
    append_long_evaluation(nb,root)
    from scripts.window_completion_notebook import append_window_completion
    append_window_completion(nb,root)
    cache=root/'outputs/upload_input_diagnosis_v1/notebook_runtime';cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('IPYTHONDIR',str(cache/'ipython'))
    os.environ.setdefault('MPLCONFIGDIR',str(cache/'matplotlib'))
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    NotebookClient(nb,km=manager,timeout=180,resources={'metadata':{'path':str(root)}}).execute()
    nbf.write(nb,root/'notebooks/integration/upload_workflow_evaluation.ipynb')
    print('Executed and saved notebook:',len(nb.cells),'cells')

if __name__=='__main__':main()
