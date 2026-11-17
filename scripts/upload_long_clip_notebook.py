"""Append the frozen longer-clip comparison to the upload evaluation notebook."""
import json

def append_long_evaluation(nb,root):
    import nbformat as nbf
    folder=root/'docs/upload_validation/long_clip_v1'
    if not (folder/'report.json').exists():return
    report=json.loads((folder/'report.json').read_text())
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    nb.cells[-1].source=nb.cells[-1].source.replace('## Findings and next step','## Short-sample findings and next step (completed below)',1)
    nb.cells.extend([
        md('''## 5. Longer source-verified comparison: 180 seconds

**Why:** the short sample contains no completed makes. We need both outcomes to compare CNN and GRU fairly.

We selected the complete parent segment, `practice_session_02_camera_a_test_375_555_cfr30.mp4`, before examining new predictions. Its bytes match the source-audit hash. All 21 labels name this exact video and use its 30 fps timeline: **4 made and 17 missed**. All reviewed endings are inside the 180-second clip. The label file has 18 assisted-review entries and three previously user-confirmed misses. We also inspected the four made endings visually; the source-check strips below include genuine net passages.

This recording has been used in earlier evaluations. It is a **development replay**, not a fresh independent test. No labels, model weights, preprocessing parameters or thresholds were tuned during this comparison.

The unchanged upload shooting path detects all 5,400 original 4K frames on CPU. The basket rectangle is the earlier sample selection scaled by three to native pixels, and the shooting region is the whole image. Both architectures receive **the same proposals and the same raw 32×6 trajectory inputs**. Pose and court inference are disabled for this shooting comparison.'''),
        code('''LONG = ROOT/'docs/upload_validation/long_clip_v1'
long_report = json.loads((LONG/'report.json').read_text())
protocol = long_report['protocol']
long_labels = pd.DataFrame(long_report['labels'])
per_shot = pd.DataFrame(long_report['per_shot'])
long_events = json.loads((LONG/'events.json').read_text())
long_inputs = np.load(LONG/'model_inputs.npz')
assert set(long_labels.video_id) == {Path(protocol['source']).name}
assert len(long_labels) == 21 and (long_labels.outcome=='made').sum() == 4
assert hashlib.sha256((ROOT/protocol['label_file']).read_bytes()).hexdigest() == protocol['label_sha256']
source_path = ROOT/protocol['source']
if source_path.exists():
    with source_path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == protocol['source_sha256']
assert long_report['shared_proposals_and_raw_inputs_exact']
assert long_report['upload_direct_gru_events_exact']
for event in long_events['gru']:
    event_id=event['event_id']
    assert np.array_equal(long_inputs[f'gru_{event_id}_raw'],long_inputs[f'cnn_{event_id}_raw'])
print(protocol['source'])
print('Verified:',protocol['frames'],'frames,',protocol['seconds'],'seconds; all reviewed endings fit.')
print('Source SHA-256:',protocol['source_sha256'])
print('Shared proposals/raw features: exact. Upload/direct GRU events: exact.')
print('Protected files checked:',long_report['protected_files'],'| Changed:',long_report['changed_protected_files'])
display(long_labels[['shot_id','start_frame','end_frame','outcome','label_source']])'''),
        code('''fig,ax=plt.subplots(figsize=(6,3))
ax.bar(['Made','Missed'],[4,17],color=['#37a66b','#d65b59'])
for x,n in enumerate([4,17]):ax.text(x,n+.3,str(n),ha='center')
ax.set_ylim(0,19);ax.set_ylabel('Reviewed attempts');ax.set_title('Class balance: misses dominate')
fig.tight_layout();plt.show()
display(Image(filename=str(LONG/'verified_made_examples.png')))
display(Image(filename=str(LONG/'makes_12_19_dense.png')))'''),
        md('''## 6. Compare shot detection and outcome classification separately

Attempts are matched one-to-one by positive time-interval overlap, without using the outcome labels. We retain unmatched proposals as extras and unmatched labels as missed detections. Unknown outcomes are shown separately.

- **Accuracy / 21:** correctly detected and classified reviewed attempts divided by all 21 labels. Unknowns and undetected attempts are not successes; extra events are reported separately.
- **Balanced accuracy / all labels:** average of made recall (correct makes / 4) and missed recall (correct misses / 17). This measures the full shooting pipeline on the reviewed attempts.
- **Resolved accuracy:** correct outcomes divided only by matched, resolved predictions. This can look better when the system abstains or misses shots, so it must be read alongside detection coverage.
- **Always missed:** a reference that assumes all 21 reviewed attempts are already known. It scores 17/21 accuracy but recognises no makes; it is not an automatic shot detector.

We also report a conservative matching sensitivity: require the automatic basket-interaction anchor to fall inside the reviewed action interval. An anchor outside does not prove a wrong match, but it is a reason to inspect that association.'''),
        code('''summary=[]
for model in ['gru','cnn']:
    m=long_report['metrics'][model]
    summary.append({'model':model.upper(),'proposals':m['detected_attempts'],'matched':m['matched_attempts'],
        'missed_detections':m['missed_attempts'],'extra_proposals':m['extra_attempts'],'unknown_matched':m['unknown_matched'],
        'correct / 21':m['correct_makes']+m['correct_misses'],'makes / 4':m['correct_makes'],'misses / 17':m['correct_misses'],
        'accuracy_pct':100*m['all_label_accuracy'],'balanced_pct':100*m['all_label_balanced_accuracy'],
        'resolved_accuracy_pct':100*m['classification_accuracy'] if m['classification_accuracy'] is not None else np.nan,
        'detection_precision_pct':100*m['detection_precision'] if m['detection_precision'] is not None else np.nan,
        'detection_recall_pct':100*m['detection_recall']})
summary=pd.DataFrame(summary)
display(summary[['model','proposals','matched','missed_detections','extra_proposals','unknown_matched']])
display(summary[['model','correct / 21','makes / 4','misses / 17','accuracy_pct','balanced_pct','resolved_accuracy_pct']].round(2))
baseline=long_report['baseline']
print(f"Always missed: {baseline['correct']}/{baseline['n']} = {100*baseline['accuracy']:.2f}% accuracy; 50% balanced accuracy; 0/4 makes.")
for model in ['gru','cnn']:
    m=long_report['metrics'][model]
    print(model.upper(),'anchors outside reviewed intervals:',m['anchor_outside_review_ids'],
          '| correct with stricter anchor requirement:',m['boundary_guarded_correct'],'/21')
print(f"Measured detector/decode time: {long_report['detector_seconds']:.1f}s; cached tracker/scorer replay: {long_report['replay_seconds']:.1f}s.")
print('These are CPU diagnostic timings, not total app, pose/court, Mac or live-camera throughput.')'''),
        code('''fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,model in zip(axes,['gru','cnn']):
    rows=per_shot[per_shot.model==model]
    matrix=np.array([[int(((rows.actual==actual)&(rows.predicted==predicted)).sum())
                      for predicted in ['missed','made','unknown','not_detected']]
                     for actual in ['missed','made']])
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=17)
    ax.set_xticks(range(4),['Missed','Made','Unknown','Not detected'])
    ax.set_yticks(range(2),['Actual missed','Actual made'])
    for (i,j),n in np.ndenumerate(matrix):ax.text(j,i,str(n),ha='center',va='center',color='white' if n>8 else 'black')
    ax.set_title(model.upper()+' — all 21 reviewed attempts');ax.set_xlabel('Pipeline output')
fig.tight_layout();plt.show()
fig,ax=plt.subplots(figsize=(8,4))
names=['Made recall','Missed recall','Balanced accuracy'];x=np.arange(3)
for i,model in enumerate(['gru','cnn']):
    m=long_report['metrics'][model]
    ax.bar(x+(i-.5)*.3,100*np.array([m['made_recall'],m['missed_recall'],m['all_label_balanced_accuracy']]),.3,label=model.upper())
ax.plot(x,[0,100,50],'kx--',label='Always missed (known attempts)')
ax.set_xticks(x,names);ax.set_ylim(0,110);ax.set_ylabel('Percent');ax.legend()
ax.set_title('Class-specific recall prevents majority-class accuracy from hiding failures')
fig.tight_layout();plt.show()'''),
        md('''## 7. Inspect individual disagreements and failure examples

The table keeps every reviewed attempt, including misses, abstentions and any undetected actions. Example selection is deterministic: every error or abstention from either classifier. Cyan points in the visual review, where present, are detector-track measurements, not manual corrections. Display lines between points are visual guides only.

Use the saved full-action review clips when judging a label or outcome. The stills are an explanation aid, not a replacement for the complete shooting action. No displayed failure was removed from the metrics.'''),
        code('''wide=per_shot.pivot(index=['label_id','actual'],columns='model',values='predicted').reset_index()
display(wide)
display(per_shot[(~per_shot.correct)|(~per_shot.anchor_in_review)][['model','label_id','actual','predicted','event_id','anchor_seconds','observed','reason','anchor_in_review']])
for model in ['gru','cnn']:
    extras=long_report['metrics'][model]['extras']
    print(model.upper(),'unmatched proposals:',len(extras))
    if extras:display(pd.DataFrame([{'event':r['shot_id'],'start_s':r['shooting']['attempt_start_seconds'],
                                    'end_s':r['shooting']['attempt_end_seconds'],'prediction':r['shooting']['outcome']} for r in extras]))
examples=json.loads((LONG/'visual_examples.json').read_text())
print('Example label IDs:',examples['label_ids'])
for name in examples['figures']:
    display(Image(filename=str(LONG/name)))'''),
        code('''# Optional full-action video review. Reading the notebook does not start playback automatically.
PLAY_LONG_REVIEW_CLIPS = False
if PLAY_LONG_REVIEW_CLIPS:
    from IPython.display import Video
    for clip in examples['clips']:
        path=ROOT/clip['path']
        print('Label',clip['label_id'],'| reviewed',clip['actual'],'| GRU',clip['gru'],'| CNN',clip['cnn'])
        if path.exists():display(Video(filename=str(path),embed=False))
        else:print('Restore the local review clip:',path)'''),
        md('''## 8. Why shot 18 is unknown even though the video continues

The final upload result is not always the neural classifier's decision. `courtvision/uploads/pipeline.py` replaces any event whose `ending_complete` flag is false with unknown and labels the reason `incomplete_recording_end`.

For shot 18, the accepted event is **not terminal**: it ends at 150.9 seconds, while the recording continues to 180 seconds. Its basket-interaction anchor is frame 4490 and its window ends at frame 4527. That leaves **37 post-anchor ticks**, one short of the existing guard's required 38. All 32 sampled steps have observations, so this is not a missing-detection count failure.

Before that upload guard, GRU predicts missed and CNN predicts made from identical inputs. The upload wrapper changes both to unknown. This explains why the final upload scores tie even though the underlying models differ on one shot. The reason text incorrectly suggests the physical recording ended. We have not bypassed this guard, changed a window or promoted these pre-guard predictions to final results.

**Next engineering check:** distinguish an actual end-of-file from a too-short candidate window, then test whether waiting for genuine subsequent frames completes the window safely. Retest all shots before changing production behaviour; do not simply turn every unknown into a class.'''),
        code('''changed=per_shot[per_shot.predicted!=per_shot.pre_upload_outcome]
display(changed[['model','label_id','actual','pre_upload_outcome','pre_upload_made_score',
                 'predicted','terminal','post_anchor_ticks','required_post_anchor_ticks','reason']].round(4))
print('Pre-upload decisions are diagnostics, not the headline deployed/upload results.')
for model in ['gru','cnn']:
    print(model.upper(),'correct before upload-specific abstention:',long_report['metrics'][model]['pre_upload_correct'],'/21')
assert set(changed.label_id)=={18} and not changed.terminal.any()
assert (changed.post_anchor_ticks==37).all() and (changed.required_post_anchor_ticks==38).all()'''),
        md('## Longer-clip findings and next step\n\n'+(folder/'findings.md').read_text())
    ])
