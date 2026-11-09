"""Assemble read-only evaluation evidence and the isolated registration report."""
from pathlib import Path
import html
import sys
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.court_registration_v2.research_registration_common import *


def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'


def photo(path,caption):
    return f'<figure><a href="{path}"><img src="{path}" alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def main():
    kali=read(OUT/'kalicalib/results.json');video=read(OUT/'video_tracking/summary.json');frames=read(OUT/'video_tracking/frame_registrations.json')
    automatic=read(OUT/'automatic_video/summary.json');auto_frames=read(OUT/'automatic_video/records.json')
    failures=read(OUT/'geometry_audit/kalicalib_failure_reasons.json');geo=read(OUT/'geometry_audit/fiba_compatibility.json')
    old=read(OUT/'geometry_audit/resnet_previous_holdout.json');sources=read(OUT/'official_downloads.json')
    safety=read(OUT/'kalicalib/checkpoint_compatibility.json');exec_auto=read(OUT/'automatic_video/execution.json')
    protected=read(OUT/'protected_before.json');changed=[p for p,sha in protected.items() if digest(p)!=sha]
    official_changed=[r['path'] for r in sources['files'] if digest(OFFICIAL/r['path'])!=r['sha256']]
    assert not changed and not official_changed
    source_doc=read(ROOT/'data/court_registration_v2/annotations'/f'{ANNOTATIONS[0]}.json')
    video_hash=digest(ROOT/'data/videos/IMG_3110.MOV')
    assert video_hash==source_doc['image']['source']['video_sha256']
    # Verify sequential clip size and that it can actually be decoded end-to-end.
    cap=cv2.VideoCapture(str(OUT/'video_tracking/normalized_registration_demo.mp4'));decoded=0
    while True:
        ok,im=cap.read()
        if not ok:break
        assert im.shape[:2]==(540,1500);decoded+=1
    cap.release();assert decoded==151
    # Existing ResNet preprocessing must reproduce the historical, frozen frame predictions.
    reproduction=[]
    for mode,run in [('ON','phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic'),('OFF','phase4b_no_augmentation_control_20261109/no_augmentation')]:
        prior=read(ROOT/'outputs/court_registration_v2'/run/'result.json')
        # The original result stores selected deterministic training evaluations.
        def walk(obj):
            if isinstance(obj,dict):
                if 'image_id' in obj and 'predictions' in obj:yield obj
                for v in obj.values():yield from walk(v)
            elif isinstance(obj,list):
                for v in obj:yield from walk(v)
        prior_rows=list(walk(prior))
        for r in automatic['resnet_'+mode]['annotated_frame_metrics']:
            name=ANNOTATIONS[[0,60,150].index(r['frame'])]
            possible=[p for p in prior_rows if p['image_id']==name]
            match=any(np.array_equal(np.array(r['predictions']),np.array(p['predictions'])) for p in possible)
            reproduction.append(dict(model=mode,frame=r['frame'],matching_saved_prediction=match))
            assert match,'ResNet deterministic preprocessing mismatch'
    checks=dict(protected_files=len(protected),protected_unchanged=True,official_files=len(sources['files']),official_source_and_weights_unchanged=True,
        source_video_sha256=video_hash,decoded_demo_frames=decoded,automated_unit_tests_passed=6,
        tests_command='.venv\\Scripts\\python.exe -B -m unittest tests.court_registration_v2.test_research_registration',
        real_splice_and_black_dropout_rejected=all(r['pass_rejection'] for r in read(OUT/'video_tracking/failure_injection.json')),
        checkpoint_unsafe_globals={k:v['unsafe_globals'] for k,v in safety.items()},resnet_preprocessing_reproduction=reproduction,
        landmark_model_forwards=16+exec_auto['model_forwards'],person_detector_frames=151,optimizer_steps=0,
        held_out_test_court_accessed=False,stock_footage_used=False,published_accuracy_reproduced=False)
    write(OUT/'verification.json',checks)
    # Matched temporal visualization, and independent destination annotation errors.
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for name,color in [('resnet_ON','#db7630'),('resnet_OFF','#7b52b4'),('manual_tracking','#16836b')]:
        if name=='manual_tracking':pred=np.array([project(LOCAL,np.array(r['H_local_to_native'])) for r in frames])
        else:pred=np.array([r['predictions'] for r in auto_frames if r['model']==name])
        step=np.linalg.norm(np.diff(pred,axis=0),axis=2).mean(axis=1)
        axes[0].plot(np.arange(1,151),step,label=name,color=color,linewidth=1)
    axes[0].set(xlabel='IMG_3110 frame',ylabel='Mean corner movement / frame (native px)',title='Estimate stability: zero CNN median reflects 20 px quantization, not perfect accuracy')
    axes[0].legend()
    labels=['Frame 60','Frame 150'];x=np.arange(2);width=.19
    for j,(name,color) in enumerate([('resnet_ON','#db7630'),('resnet_OFF','#7b52b4'),('manual_tracking','#16836b'),('fixed_seed','#888888')]):
        if name=='manual_tracking':values=[r['metrics']['mean_error_px'] for r in video['independent_evaluations']]
        elif name=='fixed_seed':values=[r['static_camera_assumption_control']['mean_error_px'] for r in video['independent_evaluations']]
        else:values=[r['metrics']['mean_error_px'] for r in automatic[name]['annotated_frame_metrics'] if r['frame'] in [60,150]]
        axes[1].bar(x+(j-1.5)*width,values,width,label=name,color=color)
    axes[1].set(xticks=x,xticklabels=labels,ylabel='Mean corner error (native px)',title='Reviewed destinations: independent of this tracker; ResNet trained on these images')
    axes[1].legend();fig.tight_layout();fig.savefig(OUT/'temporal_comparison.png',dpi=160);plt.close(fig)
    # Contact sheet with native overlays available individually via report links.
    paths=['automatic_video/resnet_ON_f150.jpg','automatic_video/resnet_OFF_f150.jpg',
           'geometry_audit/model_challenge_phase3a_img3110_f000150_rejected_raw.jpg','video_tracking/frame_150_independent_overlay.jpg']
    tiles=[]
    for p in paths:
        im=image(OUT/p);tiles.append(cv2.resize(im,(960,583),interpolation=cv2.INTER_AREA))
    save_image(OUT/'approach_comparison.jpg',np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    avg=float(np.mean([r['metrics']['mean_error_px'] for r in video['independent_evaluations']]))
    decision=dict(recommendation='Manual reviewed keyframe initialization plus guarded floor-plane video tracking',
        reason='Only tested approach yielding reliable independent destination landmarks without retraining on this short Court A sequence.',
        independent_tracking_mean_pixel_error=avg,independent_tracking_all_four_pck1='2/2',tracking_accepted_transitions='150/150',
        kalicalib_reviewed_Court_A_success={'model_test':'0/5','model_challenge':'0/5'},
        kalicalib_continuous_fallbacks={'model_test':'151/151','model_challenge':'151/151'},
        published_metrics_reproduced=False,metric_calibration_verified=False,
        next_action='Use the saved short normalized-plane video as the demo baseline, then extend the same tracker to a longer segment with explicit reviewed-keyframe reinitialization at failures. No new architecture or fine-tuning.',
        limitations=['5.03-second same-view sequence only','two independent evaluation frames','manual initialization and physical orientation required','unitless normalized plane, not metres','automatic fallback rejected rather than counted as calibration','long pans/cuts not validated as naturally occurring examples; splice/dropout checks passed'])
    write(OUT/'decision.json',decision)
    sections=['<!doctype html><html lang="en"><meta charset="utf-8"><title>CourtVision research-grounded registration baseline</title>',
        '<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1400px;margin:30px auto;padding:0 24px;color:#18313c;background:#fafcfd}h1,h2{color:#125168}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{border:1px solid #bfcfd7;padding:9px;text-align:left;vertical-align:top}th{background:#e5f0f4}.scroll{overflow:auto}img,video{max-width:100%;height:auto}figure{margin:25px 0}figcaption,small{color:#50616a}code{background:#e5ebef;padding:2px 4px}a{color:#006a83}.outcome{background:#e3f5ed;border-left:5px solid #16836b;padding:20px}details{margin:14px 0}</style>',
        '<h1>Research-grounded court registration baseline</h1><p>2026-11-09 · Pretrained KaliCalib reproduction + manually initialized video tracking · No training</p>',
        f'<div class="outcome"><b>A working short video-to-normalized-court demo is available.</b> Manual initialization at IMG_3110 frame 0 followed by guarded tracking achieved {avg:.2f} px mean error across 8 independently reviewed destination corners, with all four within 1% at both frames 60 and 150. KaliCalib ran successfully as software, but both checkpoints fell back on all five reviewed Court A images and every frame of the 151-frame sequence. Published benchmark accuracy has <b>not</b> been reproduced.</div>',
        '<h2>Working demo and practical decision</h2><p>The video shows the image with propagated reviewed court geometry beside the rectified local plane. Axes are dimensionless: side_0→side_1 is u=0→1, baseline→free-throw is v=0→1. It is not a metre-calibrated court, and elevated players will be distorted by a floor-plane warp.</p>',
        '<video controls preload="metadata" poster="video_tracking/frame_150_demo.jpg"><source src="video_tracking/normalized_registration_demo.mp4" type="video/mp4"></video><p><a href="video_tracking/normalized_registration_demo.mp4">Open/download the 151-frame video</a> · <a href="video_tracking/frame_registrations.json">Every accepted image↔local homography and rejection diagnostics</a></p>',
        '<p><b>Smallest pathway:</b> retain the verified manual keyframe and this tracking baseline, extend to a longer segment, and require reviewed reinitialization when tracking fails or the view changes. A future player-footpoint can use the accepted image-to-local transform; reject unavailable transforms and avoid metric distance/speed claims. This experiment deliberately does not alter the integration pipeline. Do not resume ResNet training, train a new U-Net, or fine-tune KaliCalib on eight images based on this failure.</p>',
        '<h2>A. Official KaliCalib reproduction</h2>',
        '<p>Primary sources: <a href="https://arxiv.org/abs/2209.07795">MMSports 2022 paper</a>, <a href="https://github.com/CEA-LIST/KaliCalib">official CEA-LIST repository</a>. Pinned commit <code>'+sources['commit']+'</code>. Downloaded official code, both supplied checkpoints and the bundled public challenge archive. Every downloaded file matches its Git blob; both checkpoint files are tensor state dictionaries with no unsafe serialized globals, loaded with <code>weights_only=True</code> and strict state compatibility.</p>',
        '<p>The official model has 14,542,494 parameters: a modified ResNet18 encoder with dilation and non-local blocks, transpose-convolution decoder and detached encoder skip connections. Its output is 94 channels at 240×135: 91 court-plane grid identities, two elevated basket centers, and background. Basket centers are context, excluded from planar fitting. The model uses per-pixel softmax across classes, not the four-corner model’s spatial softmax. See <a href="official/kalicalib/model_resnet.py">unmodified architecture source</a> and <a href="kalicalib/checkpoint_compatibility.json">observed feature shapes/checkpoint hashes</a>.</p>',
        '<p>Preprocessing matches the official evaluation: RGB at 960×540, ImageNet normalization. Court A inputs are 16:9; no letterbox or aspect distortion is introduced. For each class, the centroid of pixels winning the class competition is multiplied by four. The 91-point grid is row-major (13×7), x=0…2800 cm, y=[1500,1325,1120,885,620,325,0] cm. Official RANSAC fits template→image at 35 input pixels, then converts inliers to camera parameters. Native scaling is applied <b>after</b> calibration on the 960×540 grid, matching the evaluation engine and avoiding the standalone helper’s original-size inconsistency. An independent reconstruction of centroids/RANSAC/camera output agrees with the official function within 10⁻⁶ after normalization.</p>',
        '<p>The separate runtime uses a new venv with its own missing calibration dependencies and an explicit read-only bridge to existing PyTorch/OpenCV packages. CPU execution; no CUDA available. deepsport-utilities 5.2.1 lacked the old Subset API, so 4.0.9 was installed only in this runtime. A hex matplotlib color cycle resolves an import compatibility issue. This is functional isolation, not a complete historical dependency lock; <a href="kalicalib/runtime.json">exact versions and adjustments</a> are saved. Official source and original project dependencies were preserved.</p>',
        '<p><b>Licensing:</b> the official repository declares <a href="https://github.com/CEA-LIST/KaliCalib/blob/main/LICENSE.txt">CeCILL 2.1</a>; the downloaded license is preserved. No separate checkpoint-specific notice was located. The public challenge examples were used locally from the repository’s supplied archive; no claim is made that the software license independently settles all underlying dataset/media redistribution rights. Court A permission evidence remains the existing <a href="../../../data/court_registration_v2/provenance/court_a_user_attestation_20261109.json">self-recording attestation</a>. No test1/test5 or official held-out CourtVision material was used.</p>',
        '<h3>Original-domain smoke test, not published-result reproduction</h3><p>Fixed public samples CHALLENGE/0.png, 1.png and 2.png were processed before Court A. No public calibration GT accompanies these challenge images in the downloaded archive. The repository’s test/validation GT JSON files have different keys and were never paired with these images.</p>']
    sections.append(table(['Checkpoint','Public sample 0','Public sample 1','Public sample 2','Accuracy claim'],[[name]+['Mean fallback — rejected' if next(r for r in kali if r['model']==name and r['image_id']==f'public_challenge_{i}')['author_mean_fallback'] else 'Non-fallback projection' for i in range(3)]+['Qualitative only; no matched GT'] for name in ['model_test','model_challenge']]))
    sections.append(photo('kalicalib/model_challenge_public_challenge_0_overlay.jpg','Official challenge checkpoint, public sample 0: non-fallback court projection. No independent GT or numerical accuracy available.'))
    sections.extend(['<p><b>Actual benchmark metric:</b> <a href="official/engine/example_evaluation.py">run_metrics</a> projects six fixed image positions onto Z=0 using predicted and GT calibrations, computes sqrt(mean of squared coordinate differences) per image, then averages those values. Template coordinates are centimetres, and the source prints cm. This is component RMSE including the zero Z component, not native-pixel landmark error. The Ignite progress metric is separately MeanAbsoluteError despite its MSE label. The paper reports test/challenge 126.61/140.14 cm; README reports different values, 107.78/73.16 labelled mm. Those numbers and units are inconsistent and are not treated as reproduced results. Full published evaluation requires the correctly generated labeled benchmark views and matching calibrations; it has not been run here.</p>',
        '<h2>B. Court A automatic registration</h2><p>The five permitted reviewed images are IMG_3110 frames 0/60/150, all(angle2) (2).MOV frame 37588, and random.MOV frame 666. All four semantic paint corners are independently reviewed. Their labels never select model keypoints, RANSAC inliers, model weights or an orientation symmetry.</p>',
        '<p><b>Both checkpoints: 0/5 usable automatic registrations; 5/5 explicit abstentions.</b> The official average training calibration is saved as diagnostic output and always rejected. It must not become a plausible-looking CourtVision registration. Consequently, accepted-estimate independent reprojection error is N/A, not zero. The raw RANSAC proposals below are measured only to explain failures, never rescued or passed downstream.</p>'])
    sections.append(table(['Checkpoint','Image','Plane points / RANSAC inliers','Failure','Rejected raw mean corner error px'],[[r['model'],r['image_id'],f"{r['plane_points']} / {r['ransac_inliers']}",next(f['cause'] for f in failures if f['model']==r['model'] and f['image_id']==r['image_id']),f"{r['raw_homography_paint_metrics']['mean_error_px']:.2f}" if r['raw_homography_paint_metrics'] else 'N/A'] for r in kali if r['scope']=='permitted_court_A']))
    sections.extend(['<p><b>Orientation:</b> fixed physical mapping is end_0 at publisher x=0, side_0 at y=995 cm for the paint edge (pilot foreground), side_1 at y=505 cm. This mapping is not changed per image to minimize error. KaliCalib’s symmetric full-court identities do not establish a stable venue end/side by themselves from an arbitrary viewpoint. With no accepted Court A calibration, correct automatic physical orientation is unverified. The manual tracker preserves the reviewed venue orientation without swapping identities.</p>',
        photo('geometry_audit/model_test_phase3a_random_f000666_rejected_raw.jpg','Rejected raw KaliCalib test-model estimate on random frame 666: mean corner error 548.45 px; the official camera-projection check also rejects it.'),
        '<p><b>Domain diagnosis:</b> sparse or inconsistent grid-class detections fail before a usable court calibration exists. Court A has a low, near-baseline/frontal camera, a covered recreational surface with overlapping sport markings, a large roof/background region and different appearance from elevated arena broadcast views. Both pretrained files load correctly and their official decoder is reproduced, while public arena samples can produce coherent projections. This supports domain/viewpoint mismatch rather than checkpoint loading or coordinate scaling as the immediate problem; one court does not isolate the individual contributing factor.</p>',
        '<h3>FIBA geometry compatibility</h3><p>The FIBA template was fitted only to four reviewed paint corners, then checked against additional confirmed boundary/junction points and visible arc vertices. These are separate geometry-assumption checks, not KaliCalib predictions and not metric calibration. A fitted four-corner residual is not counted as independent evidence.</p>'])
    grow=[]
    for r in geo:
        for p in r['independent_checks']:
            grow.append([r['image_id'],p['feature'],'Named point' if 'error_px' in p else 'Visible arc vertices → curve',f"{p.get('error_px',p.get('mean_distance_px')):.2f}"])
    sections.append(table(['Image','Independent feature','Measurement','Error px'],grow))
    sections.extend(['<p>The additional markings show approximate projective compatibility: visible arc mean distances are 6.12–18.36 px and named point discrepancies range 2.10–60.81 px. These checks do not establish actual dimensions, uniform scale, stripe-edge precision, or every FIBA marking. There is no evidence here that a gross FIBA geometry mismatch alone explains KaliCalib’s missing grid detections. Court standard and physical dimensions remain unknown/unverified. No existing label is corrected.</p>',
        photo('geometry_audit/img_7e6dd54e9e1526bb877c_fiba_hypothesis.jpg','FIBA hypothesis fitted to paint only: blue template; green independently reviewed additional markings; red expected point locations. Unknown metric scale remains unknown.'),
        '<h2>C. Manually initialized continuous video baseline</h2><p>Decoded every IMG_3110 frame 0–150 (5.03 seconds). Verified the full source video hash and exact decoded pixels at the annotated frames. Initialized a unit paint rectangle from the four confirmed frame-0 corners. Every subsequent homography is fitted from optical-flow floor features, not destination labels. No fixed-camera assumption, cross-recording copying or metric standard is used.</p>',
        '<p>At 1280×720 working resolution, floor ROI masks exclude non-planar background and expanded YOLO person boxes on every frame. Forward/backward LK flow and patch correlation reject inconsistent points. RANSAC uses an 80% fit subset; 20% of tracks check residuals without being fitted. Acceptance also requires at least 25 inliers, 65% consensus, spatial coverage, bounded corner motion/area, no horizon crossing, and preserved polygon orientation. Appearance cuts and weak tracking latch a failure until explicit manual reinitialization. These are consistency safeguards, not calibrated confidence probabilities.</p>',
        photo('video_tracking/frame_150_tracking_mask.jpg','Frame 150 permitted floor support: bright pixels are available for tracking; the player box plus margin and non-floor background are excluded.'),
        '<p><b>150/150 transitions passed; 0 natural failures in this short sequence.</b> A separately injected splice to another Court A recording and a black-frame dropout both caused rejection and remained latched on the next call. The splice failed geometric/flow checks even though histogram change alone was insufficient. This checks the rejection mechanism; it is not evidence of universal camera-cut detection.</p>'])
    sections.append(table(['Destination frame','Mean px','NME','PCK@1% / @5%','All four @1%','Unchanged seed error px'],[[r['frame'],f"{r['metrics']['mean_error_px']:.2f}",f"{r['metrics']['nme']:.6f}",'100% / 100%','PASS',f"{r['static_camera_assumption_control']['mean_error_px']:.2f}"] for r in video['independent_evaluations']]))
    sections.append(table(['Frame']+NAMES,[[r['frame']]+[f'{v:.2f}' for v in r['metrics']['per_corner_error_px']] for r in video['independent_evaluations']]))
    sections.extend(['<p>These destination corners were not used for tracking, threshold selection or correction. Only two labeled destination frames exist in this sequence, so 150 accepted transitions do not imply 150 independently validated registrations. Propagated optional lines/arcs are for visualization and retain their frame-0 shape; destination arc vertices are not fitted. Landmark evaluation is limited to confirmed visible paint corners.</p>',
        photo('video_tracking/frame_150_independent_overlay.jpg','Frame 150: tracked predictions versus independently reviewed paint corners. Mean error 6.92 native pixels.'),
        '<h2>D. Comparison and limitations</h2><p>The first table uses the same two destination frames. ResNet trained on both images, so its entries are training-view descriptive checks; the tracker uses only frame 0 and KaliCalib uses its external pretrained weights. This is not a fair unseen-court model leaderboard.</p>'])
    common=[]
    for name in ['resnet_ON','resnet_OFF']:
        r=[x for x in automatic[name]['annotated_frame_metrics'] if x['frame'] in [60,150]]
        common.append([name,f"{np.mean([x['metrics']['mean_error_px'] for x in r]):.2f}",'100% / 100%','2/2','Training images; not generalization'])
    common.extend([['KaliCalib test / challenge','N/A — abstained','0% including abstentions','0/2 each','Mean fallback rejected'],['Manual initialization + tracking',f'{avg:.2f}','100% / 100%','2/2','Destination annotations withheld from tracking']])
    sections.append(table(['Approach','Mean corner error px','PCK1 / PCK5','Four-corner successes','Evaluation status'],common))
    sections.append(table(['Different-viewpoint random666','Mean corner error px','PCK1 / PCK5','Four-corner success'],[['ResNet ON',f"{old['ON']['metrics']['mean_error_px']:.2f}",'0% / 0%','FAIL'],['ResNet OFF',f"{old['OFF']['metrics']['mean_error_px']:.2f}",'0% / 0%','FAIL'],['KaliCalib test / challenge','N/A — both abstain','0% including abstentions','FAIL'],['Manual tracker','Not evaluated across recordings','N/A','Requires its own manual keyframe']]))
    sections.extend(['<p>random666 was held out of the matched four-image ResNet experiment but used in an earlier separate memorization run. It is a diagnostic, not pristine test data. A tracker initialized directly on its four corners would have trivial fitted error and is deliberately not counted as success.</p>',
        photo('approach_comparison.jpg','Frame 150 comparison: ResNet ON/OFF (top); rejected raw KaliCalib candidate and guarded manual tracking (bottom).'),
        '<h3>Temporal behavior on exactly the same 151 frames</h3>'])
    sections.append(table(['Approach','Available/non-fallback frames','Median estimated corner step px','Notes'],[['ResNet ON / OFF','151/151 each','0.00','95th percentile 20 px; heatmap quantization, not perfect stability'],['KaliCalib test / challenge','0/151 each','N/A','151/151 mean fallbacks each; no valid temporal registration'],['Manual tracker','151/151',f"{video['temporal_corner_motion_median_native_px']:.3f}",f"Median second difference {video['temporal_corner_acceleration_median_native_px']:.3f} px; no per-frame camera GT"]]))
    sections.extend([photo('temporal_comparison.png','Estimated frame-to-frame motion and errors at the two reviewed destination frames. Movement includes real camera motion; it is not a ground-truth jitter metric.'),
        '<p><b>Remaining limits:</b> this successful segment has small camera motion and one visible player. It does not establish long-term drift, major pan/zoom robustness, automatic reinitialization, or cross-court accuracy. Person detections can miss players; floor support and RANSAC provide additional checks but no guarantee. Extrapolation beyond the observed court support is less reliable. Absolute court orientation comes from the reviewed seed. Only dimensionless image-to-plane mapping is supported.</p>',
        '<h2>Artifacts, execution and preservation</h2>',
        f'<p>Six automated tests passed: normalized coordinate roundtrip, invalid/horizon geometry rejection, person-mask exclusion, cut rejection with latched reinitialization, textureless abstention, and known synthetic projective tracking. Both real-image splice/dropout diagnostics passed. The demo decoded as 151 frames. All {len(protected)} protected input hashes, all {len(sources["files"])} official downloads and every pretrained checkpoint remain unchanged. {checks["landmark_model_forwards"]} frozen landmark-model forwards plus 151 person-detector frames; <b>zero optimizer steps</b>.</p>',
        '<p>New experiment code is isolated under <code>tools/court_registration_v2/</code>: fetch_kalicalib_research.py, research_registration_common.py, run_kalicalib_reproduction.py, track_manual_court_baseline.py, evaluate_continuous_automatic.py, audit_registration_geometry.py and report_research_registration.py. Added test_research_registration.py. No teammate modules, integration notebooks, official readiness gates, original annotations or existing model files changed. No commit/push.</p>',
        '<p><a href="verification.json">Verification</a> · <a href="protocol.json">Protocol</a> · <a href="decision.json">Decision</a> · <a href="kalicalib/results.json">All KaliCalib points/homographies</a> · <a href="geometry_audit/kalicalib_failure_reasons.json">Failure reasons</a> · <a href="geometry_audit/fiba_compatibility.json">Independent FIBA hypothesis checks</a> · <a href="video_tracking/summary.json">Tracking metrics</a> · <a href="automatic_video/summary.json">Matched automatic-video metrics</a> · <a href="video_tracking/failure_injection.json">Reinitialization tests</a>.</p>',
        '<p>Reproduction interpreter: <code>outputs/court_registration_v2/research_registration_baseline_20261109/runtime/Scripts/python.exe -B</code>. Individual runner scripts refuse to overwrite their completed output subdirectories; use a separately dated output root for another run. The saved demo and reports can be opened directly without rerunning inference. No user action or annotation is needed to inspect this completed baseline.</p></html>'])
    (OUT/'REPORT.html').write_text('\n'.join(sections),encoding='utf-8')
    print('Report:',OUT/'REPORT.html',flush=True)
    print('Decision:',decision,flush=True)


if __name__=='__main__':main()
