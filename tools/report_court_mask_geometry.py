"""Render the saved geometry diagnostic; does not rerun or tune algorithms."""
from pathlib import Path
from html import escape
import json
import os

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/court_mask_geometry_benchmark_20261108'


def table(headers,rows):
    return '<table><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</table>'


def fmt(x,d=2):return '—' if x is None else f'{x:.{d}f}'


def main():
    results=json.loads((OUT/'results.json').read_text());summary=json.loads((OUT/'summary.json').read_text())
    manifest=json.loads((OUT/'benchmark_manifest.json').read_text());entries=manifest['images']
    groups=json.loads((OUT/'grouping.json').read_text())['groups']
    matched={}
    for method in ['polygon','boundary_lines','explicit_lines']:
        rows=[x for x in results if x['method']==method and x['evaluation']['full_gt']]
        matched[method]=dict(images=len(rows),points=sum(len(x['evaluation']['errors_pixels']) for x in rows),
            mean_error_pixels=float(np.mean([e for x in rows for e in x['evaluation']['errors_pixels'].values()])),
            nme=float(np.mean([x['evaluation']['nme'] for x in rows])),
            per_landmark_mean={k:float(np.mean([x['evaluation']['errors_pixels'][k] for x in rows])) for k in 'ABCD'},
            mean_reference_grid_error_pixels=float(np.mean([x['evaluation']['homography']['reference_grid_mean_error_pixels'] for x in rows])))
    (OUT/'matched_complete_image_metrics.json').write_text(json.dumps(matched,indent=2),encoding='utf8')
    queues=dict(coordinate_gt_missing=[x['id'] for x in entries if x['gt_label_path'] is None],
        mask_vs_visibility_disagreement=['photo_146','photo_148'],
        largest_corner_disagreements=['photo_030','photo_031','photo_032'],
        clipping_and_refinement_failure=['photo_017','broadcast_3'],
        missing_source_paint_mask=['broadcast_1'],
        note='Review only. No new coordinates or visibility states were invented, and source annotations are unchanged.')
    (OUT/'review_queue.json').write_text(json.dumps(queues,indent=2),encoding='utf8')
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    complete=[r for r in results if r['method']=='polygon' and r['evaluation']['full_gt']]
    names=[r['id'] for r in complete]
    series={method:[np.mean(list(next(x for x in results if x['id']==n and x['method']==method)['evaluation']['errors_pixels'].values())) for n in names] for method in ['polygon','boundary_lines']}
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(names))
    ax.bar(x-.18,series['polygon'],.36,label='Contour polygon + human orientation',color='#4078a8')
    ax.bar(x+.18,series['boundary_lines'],.36,label='Boundary lines + human orientation',color='#df8d3c')
    ax.set_xticks(x,names,rotation=40,ha='right');ax.set_ylabel('Mean corner error (original 640×640 pixels)')
    ax.set_title('Same 11 complete images / 44 landmarks — GT masks, not CNN predictions')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'complete_image_comparison.png',dpi=160);plt.close(fig)
    method_rows=[]
    for method in ['polygon','boundary_lines','explicit_lines']:
        s=summary[method];m=matched[method]
        method_rows.append([method,str(s['full_gt_images']),f"{s['full_success5']}/{s['full_gt_images']}",f"{s['full_success1']}/{s['full_gt_images']}",
            fmt(m['mean_error_pixels']),fmt(m['nme'],5),f"{s['evaluated_points']}/{s['visible_gt_points']}",fmt(s['pck5_including_abstentions']*100)+'%'])
    key_rows=[]
    for method,m in matched.items():key_rows.append([method]+[fmt(m['per_landmark_mean'][k]) for k in 'ABCD'])
    case_rows=[]
    for r in results:
        if r['method']=='arbitrary_order_negative_control':continue
        e=r['evaluation'];h=e['homography'];link=f'<a href="{r["overlay"]}">{escape(r["id"])}</a>'
        case_rows.append([link,r['method'],' / '.join(fmt(e['errors_pixels'].get(k)) for k in 'ABCD'),fmt(e['nme'],5),
             f"{e['hits5']}/{e['visible_gt_count']}" if e['visible_gt_count'] else 'unscored',
             'yes, conditional' if h.get('numerically_valid') else 'no',fmt(h.get('reference_grid_mean_error_pixels')),
             escape(e['status'])+'<br>'+escape(r['geometry']['reason'])])
    source_rows=[]
    for entry in entries:
        source=entry.get('archive_member',entry.get('image_path'))
        source_rows.append([entry['id'],escape(entry['group']),escape(entry['selection_note']),escape(entry['gt_review_status']),'<code>'+escape(source)+'</code>'])
    group_rows=[[escape(k),', '.join(v)] for k,v in groups.items()]
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CourtVision mask-to-corner geometry benchmark</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#eef2f5;color:#192b3b;margin:0}main{max-width:1220px;margin:auto;padding:32px;background:white}h1{line-height:1.2}h2{margin-top:34px}table{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}th,td{border:1px solid #cbd6e0;padding:8px;text-align:left;vertical-align:top}th{background:#e9f0f6}code{font-size:12px;overflow-wrap:anywhere}img{max-width:100%;height:auto}figure{margin:24px 0}figcaption{color:#435c71;font-size:14px}a{color:#075e9b}.finding{background:#edf6f1;border-left:5px solid #288257;padding:18px}.warning{background:#fff5df;border-left:5px solid #b78618;padding:18px}li{margin:7px 0}@media print{main{padding:0}body{background:white}}</style>
<main><h1>CourtVision mask-to-corner geometry benchmark</h1><p>8 November 2026 · 19 diagnostic examples · No CNN training</p>
<div class="finding"><strong>Binary paint masks can produce useful corner locations, but this benchmark does not establish reliable automatic A/B/C/D detection.</strong> With explicit human orientation assistance, both polygon and fitted-boundary methods pass the loose PCK@5% criterion on all 11 complete, reviewed external images. Naming, visibility, clipping and label quality remain unresolved for an autonomous system.</div>

<h2>Scope and ground truth</h2>
<p>The set contains <strong>14 existing human-reviewed photos</strong>, three visually inspected broadcast challenges and the <strong>two local CVAT images as separate line-mask diagnostics</strong>. The 14 photos contain 11 complete examples (44 visible points), one partial example (three visible points, C not visible), and two examples with all four landmarks reviewed as not visible. The latter may have annotated paint regions without sufficiently verified visible corner locations.</p>
<p>Only IMG_3110 has verified native-resolution manual calibration among the two local line examples. Therefore 15/19 images have existing reviewed coordinate/visibility labels, including two all-not-visible cases; four examples lack independent coordinate ground truth. Three broadcast cases provide occlusion, truncation and missing-mask checks but no fabricated pixel-error scores. The pilot is qualitative only. No independent occluded-corner accuracy claim can be made from these labels.</p>
<p>A separate <a href="benchmark_manifest.json">benchmark manifest</a> records exact image/label identities, checksums, archive members, original groups, source metadata, semantic cues and copied diagnostic ground truth. No training split was created. All 19 examples are development diagnostics, already inspected, not a new blind test.</p>

<h2>Methods and identity separation</h2>
<ol>
<li><strong>Binary polygon:</strong> external paint union only → contour → 2%-perimeter polygon approximation. Require one substantial component, four convex non-collinear vertices and at least 0.8 mask/quadrilateral IoU. Withhold corners within 1% of the shorter image dimension from the border.</li>
<li><strong>Binary boundary lines:</strong> start from the same observed quadrilateral; fit Huber lines to contour support in the middle 80% of each side; intersect adjacent lines. Reject unsupported fits, degeneracy or movements beyond 3% of the image diagonal. No four-point shape is forced onto an incompatible mask.</li>
<li><strong>Explicit lines:</strong> keep the CVAT IDs separate: baseline=4, lane boundaries=3, free-throw segment/arc=2. Fit baseline/two lanes, then select straight free-throw support near the far lane endpoints before intersection. The semicircular class-2 arc is not fitted as a straight line.</li>
</ol>
<p>Settings were fixed before this run; there was no parameter search or tuning to a test split. All geometry operates at each supplied image’s pixel resolution (external exports are already stretched 640×640; local images are 2447×1372 and 3840×2160). No synthetic perturbation or learned mask is included.</p>
<p>The exact template is A=(5.05,0), B=(5.05,5.8), C=(9.95,5.8), D=(9.95,0), read from existing schemas and checked against the local calibration. A/D are baseline corners, B/C free-throw corners, and AB/CD lane sides. Screen-left ordering is not the definition.</p>
<div class="warning"><strong>The named results are orientation-assisted.</strong> A coarse reviewed baseline location and a direction toward the A end are supplied separately. These cues transcribe known physical identity; they are not independently learned or automatically discovered. Coordinate ground truth is not passed into extraction, fitting or assignment. Without the cue, binary geometry deliberately returns unnamed candidates and abstains from A/B/C/D. Explicit baseline/FT line labels help, but A/D handedness still needs evidence. This run implements no autonomous RGB semantic-orientation detector.</div>
<p>As a negative control, assigning A/B/C/D directly in OpenCV contour order produced identity mistakes on <strong>11/11 complete photos (36/44 identities wrong)</strong>, with PCK@5% only 21.28% over all 47 visible reference points. Assisted mapping had zero identity swaps on those 11 photos. That is evidence that the supplied semantic mapping works, not that mask-only identity is solved.</p>

<h2>Measured results</h2>
<p>Mean pixel error and NME in the table below use complete reference images only, allowing a matched comparison: 11 photos / 44 points for the two binary methods; one image / four points for explicit lines. NME divides Euclidean pixel error by image diagonal. The final PCK column includes every visible labelled point, counting abstentions as misses, including the partial photo.</p>
'''+table(['Method','Complete GT images','All four ≤5%','All four ≤1%','Mean error px (complete)','NME (complete)','Visible points returned / GT','PCK@5% including abstentions'],method_rows)+table(['Mean pixel error, complete cases','A','B','C','D'],key_rows)+'''
<p><strong>Matched comparison:</strong> boundary fitting reduces mean error from 8.32 to 7.87 px (about 0.44 px, 5.3%) on the same 44 points. It improves A/B/D on average but worsens C. Only 3/11 polygon and 4/11 fitted-line examples put all four corners within 1% of the diagonal. At 640×640, 5% permits 45.25 px error—too loose to establish calibration quality.</p>
<p>Including the three visible partial-case points, polygon NME is 0.00867 with 47/47 returned points. Boundary-line NME is 0.00870 on 44 returned points; its coverage-adjusted PCK@5% is 44/47=93.62%. Conditional PCK on returned visible points is 100% for both. Do not compare the conditional means without accounting for the omitted partial case. <a href="summary.json">Full denominators and group-macro metrics</a> and <a href="matched_complete_image_metrics.json">matched-case metrics</a> are saved.</p>
<figure><img src="complete_image_comparison.png" alt="Matched per-image polygon and boundary-line errors"><figcaption>Ground-truth masks with explicit human semantic orientation; not predicted segmentation or independent CNN results.</figcaption></figure>

<h2>Failures, partial visibility and occlusions</h2>
<ul>
<li><strong>photo_017:</strong> polygon extraction returns A/B/D with errors 1.00/0.82/1.23 px and leaves C missing. No homography is attempted. Boundary refinement tries to extend the clipped contour beyond its observed support and is rejected; all three visible points are counted as misses for that method.</li>
<li><strong>photo_146 and photo_148:</strong> both masks generate four geometric vertices although all landmarks are reviewed as not visible. There is no trusted orientation cue, so no named landmarks are emitted. The four-vertex geometry remains a visibility conflict, not a successful negative prediction. No visibility accuracy is claimed.</li>
<li><strong>broadcast_0:</strong> the polygon fills through players and yields four candidates. This is amodal annotation support, not demonstrated recovery of occluded visible corners; verified A/B/C/D coordinates are absent.</li>
<li><strong>broadcast_3:</strong> two border-generated vertices are withheld. The remaining candidates stay unnamed because the baseline is outside the frame and no trusted orientation cue is supplied. No homography.</li>
<li><strong>broadcast_1:</strong> the image visibly contains paint but its source paint mask is empty. Both methods abstain. This is missing annotation, not a geometric or learned detection success.</li>
<li><strong>photo_030/031/032:</strong> the largest mask-versus-reviewed-corner disagreements occur on the grey asphalt court, up to 28.76 px. Fitting lines cannot repair an incorrectly located source mask boundary.</li>
</ul>
<p>Thus, among the 14 labelled binary examples: 11 pass the full four-corner 5% criterion; the polygon method correctly handles one partial example; two have unresolved mask/visibility conflicts. The line method loses the partial example. The three broadcast challenges remain unscored for coordinate accuracy. A reliable missing/occluded-corner policy still needs independently reviewed examples; masks alone do not supply visibility.</p>

<h2>Homography and geometric validity</h2>
<p>On the 11 complete binary reference images and the one calibrated local image, the assisted predictions provide four convex, non-collinear correspondences and a finite full-rank transform. The script checks normalized conditioning and denominator signs across the paint plane. Other numerical fits with unverified labels (broadcast_0 and the pilot) are not validated correspondences. Under the fully automatic identity policy, no complete named correspondence set is emitted.</p>
<p>Homographies here map only to a <strong>unit paint template for diagnostics</strong>. The source’s physical dimensions, old/nonstandard lane geometry and court standard are not established. Numerical invertibility does not justify a metric CourtVision homography. With only four pairs, a very small fitted reprojection residual is expected and does not measure independent accuracy; see the <a href="https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html">OpenCV homography documentation</a>.</p>
<p>Four-point fit residuals were below 0.0001 px. A more informative comparison projects a 3×3 interior grid through the predicted-corner transform and the separately supplied reviewed-corner transform: mean discrepancy is <strong>5.42 px polygon / 5.02 px boundary lines</strong> on the 11 photos. On IMG_3110 it is <strong>26.26 px mean, 33.39 px maximum</strong>, despite a corner mean of 15.99 px. These are reference-transform disagreements, not independent surveyed interior-marker errors. No additional verified physical reprojection targets are available.</p>

<h2>Per-image diagnostics</h2>
<p>Click an image ID to open its native-pixel overlay. Errors are A/B/C/D in pixels; “—” means unscored or withheld, never zero. A numerical H marked “yes, conditional” still depends on semantic assistance and unverified physical court dimensions. U1–U4 are explicitly unnamed candidates, not A/B/C/D.</p>
'''+table(['Image / overlay','Method','A / B / C / D error px','NME','PCK hits / visible GT','Numerical H','Reference grid mean px','Outcome / reason'],case_rows)+'''
<p>Contact sheets: <a href="contact_sheet_1.jpg">broadcast + local + blue court</a> · <a href="contact_sheet_2.jpg">green court</a> · <a href="contact_sheet_3.jpg">grey courts + visibility conflicts</a> · <a href="contact_sheet_4.jpg">small elevated court</a>.</p>
<figure><a href="binary_paint/photo_017_polygon.png"><img src="binary_paint/photo_017_polygon.png" alt="Partial-court case with three supported points and C withheld"></a><figcaption>Partial success without fabricated C: no four-point homography. The corresponding boundary-line method rejects its attempted extrapolation.</figcaption></figure>

<h2>Grouping and limitations</h2>
<p>The 19 cases are conservatively grouped into eight source/court buckets; these are not eight proven independent courts. All six green residential images stay together, all three grey asphalt images together, both local views together, and unknown-court photos remain one conservative bucket. The two Partizan examples share a recording group. No exact-pixel duplicates or perceptual-hash candidate pairs at distance ≤4 were found within this selected set; that does not establish scene independence.</p>
'''+table(['Source/court group','Benchmark examples'],group_rows)+'''
<p>Several external keypoint labels originated as mask-derived candidates before manual correction. Their agreement with these masks is therefore optimistic. All selected external masks come from pre-existing training archives; these images also overlap earlier keypoint training/validation/test use. This is a development comparison with no train/test partition, no independent generalization claim and no edits to existing splits. If retained for later evaluation, reserve the entire known source/court groups and every augmentation sibling from future training. The saved manifest records this policy but does not change future training configuration automatically.</p>
<p>The external 640×640 exports already contain stretching, crop/shear/flip augmentation and noise; original native versions are not available here. Reversed appearance is not evidence of an independent court. Only two same-court explicit-line images exist, only one with independent manual calibration; comparing their numerical error directly against the 640×640 photo pool would be misleading.</p>

<h2>Recommendation: A, B or C?</h2>
<ul>
<li><strong>A — Binary paint + geometry: viable as a conditional candidate extractor.</strong> Keep this route for a small future experiment. Polygon approximation is the simplest baseline; line refinement gives only a small average gain and reduces partial-case coverage. It is not yet reliable automatic calibration.</li>
<li><strong>B — Explicit line segmentation: helpful, not shown to be universally required.</strong> It directly distinguishes baseline and lane/FT semantics and works on the local diagnostics. The evidence is too small to justify replacing binary paint training with a full line model. Split straight FT and arc semantics in a future annotation policy, without rewriting originals.</li>
<li><strong>C — Abandon segmentation for YOLO Pose: not supported by this benchmark.</strong> Geometry works on clean masks; the remaining issues include semantic identity, visibility and annotation quality. YOLO Pose may later be a fair named-keypoint comparison, but no evidence here establishes it would solve these issues.</li>
</ul>
<p><strong>Immediate next step:</strong> independently review the grey-asphalt mask/corner discrepancies and the two all-not-visible cases, then add verified corner/visibility references for the three broadcast challenges and local pilot in this separate benchmark. Choose a clear centreline-versus-region-edge convention. Establish automatic baseline/handedness evidence and reliable abstention before treating any four-point result as automatic calibration. Only after that should a small binary-paint CNN be judged by end-to-end named-corner error, with source-group exclusions enforced.</p>

<h2>Reproduction and preservation</h2>
<pre><code>./.venv/Scripts/python.exe -B tools/benchmark_court_mask_geometry.py
./.venv/Scripts/python.exe -B tools/report_court_mask_geometry.py
./.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_mask_geometry.py -v</code></pre>
<p>Nine synthetic tests passed: contour-start/winding invariance under explicit semantic cues, perspective polygon/line accuracy, clipped-corner withholding, no-cue abstention, empty/multiple-mask rejection, class-schema separation, degeneracy, missing line support, and the distinction between four-point fit residual and independent reference error. Pytest was unavailable; the tests run with the standard-library unittest runner. No dependencies were installed.</p>
<p>SHA-256 checks confirm all <strong>1,513 protected source files</strong> unchanged, including source archives, masks, calibration data, expanded75 labels/manifests/images, notebooks and the existing segmentation checkpoint. No CNN was loaded or trained; no original annotation, split, integration notebook or teammate code was edited. No commit or push.</p>
<p>New reusable files: <code>courtvision/mask_geometry.py</code>, <code>tools/benchmark_court_mask_geometry.py</code>, <code>tools/report_court_mask_geometry.py</code> and <code>tests/test_mask_geometry.py</code>. Outputs are isolated in <code>outputs/court_mask_geometry_benchmark_20261108/</code>.</p>
<p>Machine-readable evidence: <a href="results.json">all predictions, errors and H checks</a>, <a href="summary.json">metrics</a>, <a href="config.json">fixed configuration</a>, <a href="grouping.json">grouping/duplicate checks</a>, <a href="review_queue.json">remaining manual review</a>, <a href="integrity.json">source integrity</a>. Geometry primitives follow <a href="https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html">OpenCV contour/approximation definitions</a>.</p>
<details><summary>Exact selected image/source inventory</summary>'''+table(['Benchmark ID','Group','Selection reason','GT review status','Original source member/path'],source_rows)+'''</details></main></html>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf8')
    print('Report:',OUT/'REPORT.html')
    print(json.dumps(matched,indent=2))


if __name__=='__main__':main()
