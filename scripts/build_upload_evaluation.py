"""Generate and execute only the new upload evaluation notebook and report."""
import csv
import json
import os
from pathlib import Path
import sys
from courtvision.uploads.storage import ROOT, read, write, sha
from courtvision.uploads.evaluation import evaluate


def main():
    import nbformat as nbf
    from nbclient import NotebookClient
    source = read(ROOT/'outputs/upload_validation/real_inference.json')
    assert len(source['runs']) == 2, 'Run both real model checks first.'
    fps = read(ROOT/'outputs/live_development_replay_v1/protocol.json')['source_fps']
    labels = [dict(id=r['shot_id'], start_seconds=int(r['start_frame'])/fps,
                   end_seconds=int(r['end_frame'])/fps, outcome=r['outcome'])
              for r in csv.DictReader((ROOT/'data/independent_test/shot_ground_truth_v2.csv').open())
              if int(r['end_frame'])/fps < 20]
    for run in source['runs']:
        run['metrics'] = evaluate(labels, run['records'])
    source.update(labels=labels, label_source='data/independent_test/shot_ground_truth_v2.csv',
                  label_sha256=sha(ROOT/'data/independent_test/shot_ground_truth_v2.csv'),
                  label_timebase=f'Original source frame / {fps}; portable sample is re-encoded at 30 fps.',
                  caveats=['Three previously used development attempts; not an independent test or accuracy guarantee.',
                           'The final action lacks complete ball-flight ending context and remains unknown.',
                           'Court coverage is evaluated for the GRU run with mapping enabled; the CNN run deliberately uses room mode.',
                           'Ground-contact and identity guards were not relaxed to increase coverage.',
                           'Full-resolution original, hardware webcam, physical miniature-hoop footage and macOS/MPS are not available here.'])
    report_dir=ROOT/'docs/upload_validation'
    report_dir.mkdir(exist_ok=True)
    write(report_dir/'reviewed_sample.json',source)
    notebook=nbf.v4.new_notebook()
    notebook.metadata.update(kernelspec=dict(name='python3',display_name='Python 3',language='python'))
    md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
    notebook.cells=[
        md('# Uploaded-video integration evaluation\n\nThis notebook evaluates the new upload workflow using the supplied **20-second development sample**, not a new independent test. Three attempts were manually reviewed in the supplied label CSV: made, made, missed. The sample ends shortly after the third attempt. All models remain frozen; no tracking thresholds were changed.\n\nDetection, classification, pose coverage and court coverage are reported separately. A detected attempt with an unknown outcome is not a miss.'),
        code("from pathlib import Path\nimport json, sys\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'courtvision').is_dir())\nsys.path.insert(0, str(ROOT))\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\nfrom IPython.display import display\nfrom courtvision.uploads.evaluation import evaluate\nreport = json.loads((ROOT/'docs/upload_validation/reviewed_sample.json').read_text())\nprint(report['scope'])\nprint(report['source'], report['source_sha256'])\nprint(report['label_timebase'])\ndisplay(pd.DataFrame(report['labels']))"),
        md('## Protocol and denominators\n\nThe browser uploads bytes to an isolated source directory. PyAV verifies a silent playback copy against original decoded presentation timestamps. The worker detects **every source frame**, selects the nearest real observation in each frozen 30 Hz outcome-model bin, and retains all pose/court timestamps. Empty bins are not filled.\n\nAttempts are matched one-to-one by positive interval overlap, without consulting made/missed labels. The table names the interval basis; early saved runs retain replay intervals with context, so inspect the three matches visually. Classification accuracy is correct / resolved **matched** outcomes. Unknowns are counted separately. Pose and court coverage use all detected attempts as the denominator. They measure availability, not correctness. Room-mode mapping is deliberately disabled.\n\nThe supplied navy profile contains ten reviewed actions from after the 20-second sample. It is restricted to the exact sample hash; it cannot be used for arbitrary uploads. General enrolment uses 10–20 reviewed usable actions, and same-source assessment excludes enrolment and earlier actions.'),
        code("rows=[]\nfor run in report['runs']:\n    metrics=evaluate(report['labels'],run['records'])\n    rows.append({'model':run['model'],'court_enabled':run['mapping'],'seconds':round(run['elapsed_seconds'],1),**{k:v for k,v in metrics.items() if k not in ['matches']}})\nmetrics=pd.DataFrame(rows).set_index('model')\ndisplay(metrics[['labelled_attempts','detected_attempts','matched_attempts','extra_attempts','missed_attempts','detection_precision','detection_recall','resolved_classifications','correct_classifications','classification_accuracy','unknown_matched','pose_feedback_available','pose_coverage','court_locations_available','court_coverage','court_enabled','seconds']])\ndisplay(metrics[['matching','interval_basis']])"),
        code("names=['Detection recall','Resolved classification accuracy','Pose coverage','Court coverage']\nkeys=['detection_recall','classification_accuracy','pose_coverage','court_coverage']\nfig,ax=plt.subplots(figsize=(10,4))\nx=np.arange(len(names))\nfor i,run in enumerate(report['runs']):\n    values=[100*(run['metrics'][key] or 0) for key in keys]\n    bars=ax.bar(x+(i-.5)*.34,values,.34,label=run['model'].upper()+(' (court off)' if not run['mapping'] else ''))\n    ax.bar_label(bars,fmt='%.0f%%',padding=3)\nax.set_xticks(x,names); ax.set_ylim(0,115); ax.set_ylabel('Percent (different denominators; see protocol)'); ax.legend()\nax.set_title('Three development attempts — coverage is not accuracy'); fig.tight_layout(); plt.show()"),
        code("details=[]\nfor run in report['runs']:\n    matched={m['shot_id']:m['actual'] for m in run['metrics']['matches']}\n    for i,row in enumerate(run['records'],1):\n        details.append(dict(model=run['model'],attempt=i,actual=matched.get(row['shot_id'],'unmatched'),predicted=row['shooting']['outcome'],consistency=row['pose']['consistency_score'],pose_reason=row['pose']['reason'],location=row['court']['xy'],location_reason=row['court']['reason'],identity=row['shooter']['reason']))\nwith pd.option_context('display.max_colwidth',150): display(pd.DataFrame(details))"),
        md('## Failure evidence and skeleton timing\n\nThe images below use decoded sample frames. Skeletons are displayed only from a reliable saved association at the frame’s presentation time. The final action may have no overlay. Failure captions distinguish wrong classification, missing association and withheld ground contact. No location is invented to fill the court plot.'),
        code("from courtvision.uploads.media import frame_at\nrun=report['runs'][0]\nfig,axes=plt.subplots(1,3,figsize=(15,4.5))\nfor i,(ax,row) in enumerate(zip(axes,run['records'])):\n    at=row['playback']['release_seconds'] or report['labels'][i]['start_seconds']\n    frame=frame_at(ROOT/report['source'],at)\n    image=frame['image']; ax.imshow(image[:,:,::-1])\n    cache=ROOT/'outputs/upload_workflow_v1/runs'/run['run_id']/(row['shot_id']+'.pose.json')\n    if cache.exists():\n        overlay=json.loads(cache.read_text())\n        nearby=next((f for f in overlay['frames'] if f['time']<=frame['seconds']<f['end_time']),None)\n        if nearby:\n            points=nearby['joints']\n            for a,b in overlay['edges']:\n                if points[a] and points[b]: ax.plot([points[a][0]*image.shape[1],points[b][0]*image.shape[1]],[points[a][1]*image.shape[0],points[b][1]*image.shape[0]],color='cyan',linewidth=1.5)\n    ax.set_title(f\"Attempt {i+1}: actual {report['labels'][i]['outcome']}\\npredicted {row['shooting']['outcome']} · PTS {frame['seconds']:.3f}s\")\n    ax.axis('off')\nfig.suptitle('Original sample pixels + supported saved skeleton; unavailable joints are not filled')\nfig.tight_layout(); plt.show()"),
        md('## Timestamp and abstention regression evidence\n\nGenerated MP4/MOV tests cover nonzero source PTS, irregular VFR intervals, 90° phone rotation, and seeking back across missing-pose intervals. Injected-model tests check both model-routing paths observe every source frame and keep an incomplete ending unknown; these are **not** accuracy evidence. Real model runs above are separate.\n\nExisting tests cover overlapping people, changed selection, missing ball contacts, ambiguous flight matches, suppressed ground contact, pending attempts, and unknown-inclusive totals. The headless Edge audit covers upload/setup, real CNN processing, reopening, all three pages, 390px layout and live-sample start/stop.'),
        code("browser_path=ROOT/'outputs/upload_validation/browser_report.json'\nif browser_path.exists():\n    browser=json.loads(browser_path.read_text()); print(browser['browser']); print('Browser exceptions:',browser['errors']); print('\\n'.join(browser['checks']))\nfrom courtvision.uploads.media import frames\nprobe=ROOT/'outputs/upload_validation/browser_vfr.mov'\nif probe.exists():\n    stamps=np.array([r['seconds'] for r in frames(probe)])\n    fig,ax=plt.subplots(figsize=(8,3)); ax.plot(stamps[1:],np.diff(stamps)*1000,'o-'); ax.set(xlabel='Presentation time (s)',ylabel='Frame interval (ms)',title='Generated VFR transport fixture — no basketball accuracy claim'); fig.tight_layout(); plt.show()"),
        md('## Limits and next evaluation\n\nThe full original 4K recording was not supplied. The sample’s known labels and prior use make this a development regression check. Three attempts cannot establish deployment accuracy. The short clip cannot validate ten-shot enrolment in a real recording; contract tests exercise that boundary. Room mode is tested by disabling mapping, not by collecting fresh miniature-hoop footage. Actual webcam hardware and macOS/MPS remain untested.\n\nKeep this integration fixed when comparing new tracker experiments. Save new experiment settings and predictions in separate run directories; report detection precision/recall independently from conditional outcome accuracy and pose/court availability. For a stronger follow-up, collect held-out players/cameras, annotate every attempt and identity, review supported ground positions, and include occlusion, moving cameras and incomplete endings.\n\nRuntime dependency details and model hashes are stored in each run’s `provenance.json`. The playback is silent. Uploaded originals, caches and completed results are retained locally under ignored output directories.')
    ]
    target=ROOT/'notebooks/integration/upload_workflow_evaluation.ipynb'
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/upload_validation/matplotlib'))
    os.environ.setdefault('JUPYTER_RUNTIME_DIR',str(ROOT/'outputs/upload_validation/jupyter'))
    os.environ.setdefault('JUPYTER_CONFIG_DIR',str(ROOT/'outputs/upload_validation/jupyter_config'))
    os.environ.setdefault('IPYTHONDIR',str(ROOT/'outputs/upload_validation/ipython'))
    # Explicit interpreter avoids a different globally registered notebook kernel.
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    NotebookClient(notebook,km=manager,timeout=180,resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(notebook,target)
    print(target)


if __name__=='__main__':main()
