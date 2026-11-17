"""Notebook evidence for bounded candidate completion; no inference on notebook read."""
def append_window_completion(nb,root):
    import nbformat as nbf
    folder=root/'docs/upload_validation/window_completion_v1'
    if not (folder/'report.json').exists():return
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    nb.cells[0].source += '\n\n**Latest update:** bounded ending-window completion is installed. See sections 9–10 (cells 26–32): both models now score 18/21 on the longer replay, with no previously correct predictions lost.'
    nb.cells[-1].source=nb.cells[-1].source.replace('## Longer-clip findings and next step','## Longer-clip findings before the window fix (continued below)')
    nb.cells.extend([
        md('''## 9. Fix short candidate windows without changing the models

**Why:** shot 18 had 37 post-anchor ticks, one short of the required 38, even though the source recording continued. The upload wrapper therefore abstained. Lowering the confidence threshold or inventing the ending would not fix the missing input context.

**Change:** already-complete windows retain their exact boundaries and input arrays. An incomplete candidate waits for genuine subsequent frames until it has the required context. After an extension, the outcome-independent anchor is checked again. The extra wait is bounded to one existing post-anchor duration (38 ticks here), so the candidate cannot follow an unrelated later shot indefinitely. A real recording end still produces unknown when context is insufficient; no frames are padded or duplicated. A bounded nonterminal failure now says `insufficient_ending_context`, rather than incorrectly claiming the recording ended.

The shared recovery code and its portable asset copy are updated together. The detector, both ensembles, training normalisation, sampler and pose models remain unchanged. Old saved predictions remain historical snapshots; a new analysis run is needed to use the fix.

**Evaluation:** replay the same detections, compare every reviewed attempt, and verify that complete input arrays remain identical. The short sample and real-video prefixes around four makes and shot 18 exercise genuine stop boundaries. Labels are used only for evaluation, not to decide when to extend a window.'''),
        code('''WINDOW = ROOT/'docs/upload_validation/window_completion_v1'
window_report=json.loads((WINDOW/'report.json').read_text())
window_rows=pd.DataFrame(window_report['per_shot'])
window_inputs=np.load(WINDOW/'inputs.npz')
window_summary=[]
for model in ['gru','cnn']:
    for variant in ['before','after']:
        rows=window_rows[(window_rows.model==model)&(window_rows.variant==variant)]
        made=rows[rows.actual=='made']; missed=rows[rows.actual=='missed']
        window_summary.append({'model':model.upper(),'version':variant,'correct / 21':int(rows.correct.sum()),
          'makes / 4':int(made.correct.sum()),'misses / 17':int(missed.correct.sum()),
          'unknown':int((rows.predicted=='unknown').sum()),'accuracy_pct':100*rows.correct.mean(),
          'balanced_pct':50*(made.correct.mean()+missed.correct.mean())})
display(pd.DataFrame(window_summary).round(2))
display(pd.DataFrame(window_report['preservation']))
for item in window_report['preservation']:
    assert not item['lost_correct_ids']
    assert len(item['unchanged_complete_input_ids'])==item['originally_complete']==20
    for shot in item['unchanged_complete_input_ids']:
        assert np.array_equal(window_inputs[f"before_{item['model']}_{shot}"],window_inputs[f"after_{item['model']}_{shot}"])
display(window_rows[window_rows.label_id==18][['variant','model','actual','predicted','start','end','anchor','emitted','ending_complete','made_score']].round(4))
print('Made scores are uncalibrated diagnostics; they are not calibrated confidence.')'''),
        code('''fig,axes=plt.subplots(1,2,figsize=(11,4))
for i,model in enumerate(['gru','cnn']):
    rows=[r for r in window_summary if r['model']==model.upper()]
    axes[0].bar(np.array([0,1])+(i-.5)*.3,[r['correct / 21'] for r in rows],.3,label=model.upper())
    axes[1].bar(np.array([0,1])+(i-.5)*.3,[r['balanced_pct'] for r in rows],.3,label=model.upper())
axes[0].set(xticks=[0,1],xticklabels=['Before','After'],ylim=(0,21),ylabel='Correct / 21',title='17 → 18 correct; no correct prediction lost')
axes[1].set(xticks=[0,1],xticklabels=['Before','After'],ylim=(0,100),ylabel='Balanced accuracy (%)',title='69.12% → 72.06%')
for ax in axes:ax.legend()
fig.tight_layout();plt.show()
fig,axes=plt.subplots(1,2,figsize=(11,3.5))
for name,color in [('before','#c96647'),('after','#2c8b64')]:
    raw=window_inputs[f'{name}_gru_18']
    axes[0].plot(np.where(raw[:,4]>0,raw[:,1],np.nan),'.-',label=name,color=color)
axes[0].invert_yaxis();axes[0].set(xlabel='Sequence step',ylabel='Hoop-relative y',title='Same frozen sampler; completed shot-18 window');axes[0].legend()
axes[1].hlines([1,0],4490,[4527,4528],colors=['#c96647','#2c8b64'],lw=5)
axes[1].axvline(4528,color='black',linestyle='--',label='required ending tick')
axes[1].set(yticks=[1,0],yticklabels=['Before: 37 ticks','After: 38 ticks'],xlabel='Source frame / 30 Hz tick',title='One genuine additional frame: ~33 ms')
axes[1].legend();fig.tight_layout();plt.show()'''),
        md('''**Observation:** both models now call shot 18 missed. This is a window-completion fix, not retraining. Increasing the valid endpoint also changes which positions the unchanged 32-step sampler selects inside the window, so its effect is not limited to appending a single feature vector. CNN's uncalibrated made score moves from about 0.531 to 0.494, close to its decision boundary; this is not evidence of a large classifier margin.

All 20 originally complete attempts keep bit-for-bit identical raw inputs. The three existing wrong classifications (8, 11 and 19) remain wrong. We did not hide them or claim this change solves model generalisation.'''),
        md('''## 10. Test real recording cut-offs and stopping behaviour

We replayed **27 real-video prefix cases**: both 20-second sample versions, plus five cut points around each of four makes and shot 18. Each prefix ends at an actual available source frame. The test does not advance the clock, append fake measurements or consult future detections. It runs before/after for CNN and GRU (108 checks).

For shot 18, stopping at tick 4527 still leaves the event unknown. Tick 4528 supplies the missing context and permits classification. Stopping after that must not change an already completed event. The 20-second sample's third shot still stays unknown. These tests check input completeness and lifecycle behaviour, not whether every neural prediction is correct.'''),
        code('''cuts=pd.DataFrame(window_report['cutoffs'])
assert len(cuts)==108 and cuts.no_future_points.all()
assert (cuts[cuts['case'].isin(['packaged_20s','native_20s'])].predicted=='unknown').all()
display(cuts[(cuts.variant=='after') & (cuts['case'].str.startswith('label_18')|cuts['case'].isin(['packaged_20s','native_20s']))][
    ['case','model','last_tick','event_end','anchor','ending_complete','predicted','reason']])
shown=cuts[(cuts.variant=='after')&cuts['case'].str.startswith('label_18')]
fig,ax=plt.subplots(figsize=(10,3))
from matplotlib.colors import ListedColormap
ticks=sorted(shown.last_tick.unique())
matrix=[]
for i,model in enumerate(['gru','cnn']):
    group=shown[shown.model==model].set_index('last_tick')
    matrix.append([0 if group.loc[t,'predicted']=='unknown' else 1 for t in ticks])
    for j,t in enumerate(ticks):ax.text(j,i,group.loc[t,'predicted'],ha='center',va='center')
ax.imshow(matrix,aspect='auto',cmap=ListedColormap(['#c8c8c8','#90d2a6']),vmin=0,vmax=1)
ax.axvline(2.5,color='orange',linestyle='--');ax.set(yticks=[0,1],yticklabels=['GRU','CNN'],xticks=range(len(ticks)),xticklabels=ticks,xlabel='Last genuine recorded tick',title='Unknown until ending context is recorded (tick 4528)')
fig.tight_layout();plt.show()
regression=json.loads((WINDOW/'regression_44.json').read_text())
display(pd.DataFrame(regression['counts']))
display(pd.DataFrame(regression['preservation']))
assert all(not r['lost_correct_ids'] for r in regression['preservation'])
print('Additional 44-shot cached regression: no previously correct prediction lost.')'''),
        md('''## Updated findings and next step

- On the 21-shot source-verified replay, both models improve from **17/21 to 18/21 correct**, with **0 unknowns**, **2/4 makes** and **16/17 misses** recognised. Accuracy is **85.71%**, and balanced accuracy is **72.06%**. All 21 attempts still match, with no extras.
- No previously correct outcome is lost. All 20 already-complete input arrays are unchanged. The older 44-shot cached regression also improves by one correct outcome for each model, without losing a correct outcome.
- Real cut-offs remain unknown when ending context is missing. Bounded waiting prevents indefinite extension or borrowing an unrelated later shot. Repeated Stop is idempotent, and missing measurements remain missing.
- Production recovery and the portable helper now use the tested behaviour. Restart the app and start a **new** analysis to use it; saved old runs are not rewritten. Previously exported ZIPs do not automatically receive this source-code update.
- Frozen detector, classifiers, sampler and pose model files are unchanged. Tests use a mixture of frozen-model replays and explicitly synthetic lifecycle fixtures; no claim is made that fixture tests measure model accuracy.

Next investigate the remaining false make (8) and false misses (11,19), then validate on a different source-verified recording. Keep GRU as default; this limited replay does not establish CNN superiority or new-session reliability. The observed recovery is real, but the classifier still recognises only half of the four makes.''')
    ])
