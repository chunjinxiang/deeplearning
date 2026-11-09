"""Report already completed inference; never select checkpoints or alter masks."""
from pathlib import Path
from itertools import permutations
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from courtvision.court_registration_v2.core import ROOT,read_json,write_json
from courtvision.court_registration_v2.memorization import checkpoint_metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);args=parser.parse_args()
    base=ROOT/args.output;review=base/'reviewed_masks';infer=review/'inference'
    rows=read_json(infer/'metrics.json');plan=read_json(review/'mask_plan.json');source=read_json(review/'holdout_input.json')
    gt=np.asarray(source['targets']['xy']);diag=np.hypot(source['width'],source['height'])
    summary=dict(interpretation='INCONCLUSIVE: no selective improvement after player-texture masking; artifacts and preserved silhouettes prevent a causal player-dependence claim.',
        model_evaluations=18,optimizer_steps=0,background_controls=7,mask_area_pixels=plan['player_mask_area_pixels'],
        fraction_of_image=plan['fraction_of_image'],fill_bgr=plan['fill_bgr'],corner_guard_radius_px=40,models={},
        next_experiment='Frozen heatmap top-5 separated local-peak recall audit on existing Court A views; ground truth scores the diagnostic, never selects deployable predictions or checkpoints.')
    for mode in ['ON','OFF']:
        rr=[r for r in rows if r['model']==mode];original=rr[0];players=rr[1];ctrl=rr[2:]
        errors=np.array([r['mean_pixel_error'] for r in ctrl]);moves=np.array([r['mean_peak_movement_pixels'] for r in ctrl])
        hypothesis=[]
        for r in [original,players]:
            p=np.asarray(r['predictions']);d=np.linalg.norm(p[:,None]-gt[None,:],axis=-1)
            maxmatch=max(sum(d[i,a[i]]<=.05*diag for i in range(4)) for a in permutations(range(4)))
            hypothesis.append(dict(condition=r['condition'],free_throw_predicted_span_px=float(np.linalg.norm(p[2]-p[3])),
                free_throw_gt_span_px=float(np.linalg.norm(gt[2]-gt[3])),max_unique_correct_corners_if_all_semantic_ids_ignored=int(maxmatch),
                note='Oracle upper bound for diagnosis only; primary metrics never permute channel IDs.'))
        untouched=[]
        for c in plan['conditions'][2:]:
            mask=cv2.imread(str(review/c['mask']),0)>0
            untouched.append(not any(mask[int(round(y)),int(round(x))] for x,y in original['predictions']))
        summary['models'][mode]=dict(original_mean_error_px=original['mean_pixel_error'],player_masked_mean_error_px=players['mean_pixel_error'],
            player_error_delta_px=players['mean_pixel_error']-original['mean_pixel_error'],player_error_delta_percent=100*(players['mean_pixel_error']/original['mean_pixel_error']-1),
            player_per_corner_error_delta_px=[players['errors'][k]['pixel_error']-original['errors'][k]['pixel_error'] for k in original['errors']],
            player_peak_movements_px=players['peak_movement_pixels'],background_error_mean_px=float(errors.mean()),
            background_error_median_px=float(np.median(errors)),background_error_range_px=[float(errors.min()),float(errors.max())],
            background_mean_peak_movement_range_px=[float(moves.min()),float(moves.max())],
            player_improvement_exceeds_controls=False,all_background_masks_preserve_original_peak_pixels=all(untouched),
            identity_geometry_diagnostics=hypothesis)
    write_json(base/'summary.json',checkpoint_metadata(summary))
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    sheet=Image.new('RGB',(2880,1230),'#14232c')
    detail=Image.new('RGB',(2580,880),'#14232c')
    for n,mode in enumerate(['ON','OFF']):
        for j,condition in enumerate(['original','players','control_1']):
            full=Image.open(infer/'overlays'/f'{mode}_{condition}.png')
            sheet.paste(full.resize((960,615)),(j*960,n*615))
            # Overlay has 90px header; native ROI covers people and paint corners.
            detail.paste(full.crop((650,570,1510,920)),(j*860,n*440+70))
            ImageDraw.Draw(detail).text((j*860+10,n*440+10),f'{mode} | {condition} | native-scale detail',font=font,fill='white')
    sheet.save(base/'original_players_background_comparison.jpg',quality=96)
    detail.save(base/'player_region_comparison.png')
    table='';per_corner=''
    for r in rows:
        table+=f'<tr><td>{r["model"]}</td><td><a href="reviewed_masks/inference/overlays/{r["model"]}_{r["condition"]}.png">{r["condition"]}</a></td><td>{r["mean_pixel_error"]:.2f}</td><td>{r["nme"]:.6f}</td><td>{100*r["pck1"]:.0f}%</td><td>{100*r["pck5"]:.0f}%</td><td>{int(r["all_four_success_5pct"])}/1</td><td>{r["mean_peak_movement_pixels"]:.2f}</td></tr>'
        for i,(role,e) in enumerate(r['errors'].items()):
            x,y=r['predictions'][i];hx,hy=r['heatmap_peak_xy'][i]
            per_corner+=f'<tr><td>{r["model"]} / {r["condition"]}</td><td>{role}</td><td>{e["pixel_error"]:.2f}</td><td>{e["nme"]:.6f}</td><td>{int(e["pck1"])}/{int(e["pck5"])}</td><td>({x:.1f}, {y:.1f})</td><td>({hx}, {hy})</td><td>{r["peak_movement_pixels"][i]:.2f}</td></tr>'
    control_table=''
    for c in plan['conditions'][2:]:
        dx,dy=c['shift']
        description='Mixed vegetation/columns and floor' if dy==0 else ('Upper non-player architecture/vegetation' if dy<0 else 'Non-player foreground floor and line segments')
        control_table+=f'<tr><td>{c["name"]}</td><td>{dx}, {dy}</td><td>{description}</td><td>{plan["player_mask_area_pixels"]}</td></tr>'
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Court A player masking sensitivity</title>
<style>body{font:17px/1.5 Segoe UI,Arial;max-width:1300px;margin:30px auto;padding:0 20px;color:#233644}table{border-collapse:collapse;width:100%;font-size:15px}td,th{border:1px solid #ccd6dc;padding:8px;text-align:left}th{background:#edf3f6}img{max-width:100%}pre{white-space:pre-wrap;background:#edf3f6;padding:15px}.note{padding:15px;background:#fff1d2}a{color:#155e8c}</style>
<h1>Controlled player-masking sensitivity test</h1>
<p><strong>Conclusion: INCONCLUSIVE player dependence; no selective improvement from masking player texture.</strong> Augmentation ON changes from 452.10 to 453.40 px mean error; OFF changes from 333.71 to 437.85 px. Neither recovers a correct named corner at 5%. Background controls also cause large changes, including improvements. These are exploratory interventions on one previously inspected same-court holdout, not unbiased validation or model selection.</p>
<h2>Protocol fixed before inference</h2>
<p>Both frozen diagnostic checkpoints; random.MOV frame 666 only, native 1920 x 1080. Two visible players were segmented with image-based silhouette seeds and OpenCV GrabCut, visually inspected at native resolution, and constrained to the silhouette to remove support-bar leakage before inference. Approximate boundaries include a small safety margin. The masks are assistant-inspected diagnostics, not human-certified segmentation ground truth. The original image and reviewed landmark annotation are untouched.</p>
<p>All masked conditions replace exactly 23,570 native pixels (1.1367% of the image) with the same constant BGR [167, 186, 187], the original image's per-channel median. Seven controls translate the exact combined silhouette without clipping, overlap with either player, or overlap with a protected landmark disk. All four 40px-radius corner neighborhoods remain pixel-for-pixel unchanged. The basketball is retained; tiny touching-finger/boundary uncertainty and shadows remain.</p>
<p class="note">This removes player color/texture, not their silhouette or all contextual evidence. The flat human-shaped patches introduce edges and unnatural content; controls reproduce those shapes elsewhere. Different locations obscure different background/line information. These interventions are not true player-free counterfactual photographs, and equal-area placements are not independent samples for statistical significance.</p>
<p>Constant fill, mask geometry and all seven placements were fixed before model inference. Initial masks and their refinement are preserved; no masks were revised after inspecting predictions. Details: <a href="reviewed_masks/mask_plan.json">frozen plan</a>; <a href="reviewed_masks/mask_review_detail.png">native mask review</a>; <a href="reviewed_masks/conditions_before_inference.jpg">all inputs before inference</a>.</p>
<table><tr><th>Control</th><th>Native translation dx,dy</th><th>Background type</th><th>Mask pixels</th></tr>__CONTROLS__</table>
<p>Identical 384px letterboxing, normalization, 192px heatmaps and native-coordinate decoding across conditions. Both originals exactly reproduce the previous predictions and peak scores. Models stayed in evaluation/inference mode with unchanged weights; 18 forward evaluations and zero optimizer steps. No test1/test5 or official held-out court data was accessed.</p>
<h2>Every inference condition</h2>
<table><tr><th>Checkpoint</th><th>Condition / full overlay</th><th>Mean px error</th><th>NME</th><th>PCK1</th><th>PCK5</th><th>All four 5%</th><th>Mean peak movement px</th></tr>__METRICS__</table>
<p>NME and PCK thresholds use the original-image diagonal. All-four success requires all named predictions within 5% plus a valid quadrilateral. Mean movement compares each semantic peak with its original-image prediction; it is not an accuracy measure. One heatmap cell corresponds to 10 native pixels here.</p>
<p>ON background-control errors range 259.53-463.75 px (mean 390.07; median 452.10); OFF range 329.74-470.99 px (mean 376.66; median 366.29). Player masking is not better than the original or background-control mean for either checkpoint. ON control 1 happens to recover one corner at 5%; this is reported, not selected as a calibration method or improved validation result. All 18 conditions fail complete four-corner success.</p>
<h2>Original / players / first fixed background control</h2>
<p>Control 1 is the first predeclared placement, not selected after observing its error. All seven overlays and measurements are included above.</p>
<a href="original_players_background_comparison.jpg"><img src="original_players_background_comparison.jpg" alt="Both checkpoints on original, players masked and background control 1"></a>
<a href="player_region_comparison.png"><img src="player_region_comparison.png" alt="Native-scale player-region comparisons"></a>
<h2>Which semantic corners changed?</h2>
<p>ON: baseline.side_0 does not move; baseline.side_1 moves 10 px; freethrow.side_0 moves 22.36 px and its error worsens 16.59 px; freethrow.side_1 moves 14.14 px and its error improves 11.37 px. The two free-throw peaks remain inside the filled silhouettes, only 22.36 px apart versus 790.15 px between ground-truth targets. Both are within 9 px of mask boundaries, so these small shifts are especially artifact-sensitive.</p>
<p>OFF: the largest response is baseline.side_0 moving 420 px farther left, increasing error by 417.18 px. The free-throw peaks move only 22.36 px and 20 px. The side_1 free-throw prediction stays inside the flat head/upper-body silhouette and remains 599.37 px wrong. Control 1 also triggers a large baseline jump; the player-mask effect is not unique. Every background control leaves all original predicted-peak pixels untouched, yet several cause nonlocal peak-ranking changes.</p>
<p>Observed sensitivity establishes that some pixels/context affect the network. It does not establish reliance on player identity, texture, or appearance as the principal error source. Absence of improvement also does not rule out reliance on silhouette/position, retained context or residual boundary pixels.</p>
<h2>Alternative hypotheses: viewpoint and geometry</h2>
<p>The prior matched experiment shows two oblique training views versus a more frontal holdout, with different line convergence, corner layout and overlap. Small translations/scales cannot reproduce that perspective change. <a href="../phase4b_no_augmentation_control_20261109/comparison/viewpoint_comparison.jpg">Existing reviewed viewpoint comparison</a>.</p>
<p>Even allowing arbitrary semantic reassignment for diagnosis, ON can match zero unique true corners within 5% before and after player masking; OFF can match at most one of four. Therefore the failure is not merely four correct geometric corners with swapped names. ON keeps a severely compressed free-throw boundary; OFF has an invalid predicted quadrilateral. This is consistent with missing/weak spatial landmark evidence and view-specific feature learning, without establishing a single causal explanation.</p>
<p>Oracle reassignment is reported only as a diagnostic upper bound in <a href="summary.json">summary.json</a>; primary errors retain the original semantic channel IDs. No homography or physical-dimension inference was performed.</p>
<h2>Single recommended next experiment</h2>
<p><strong>Run a frozen-heatmap candidate-recall audit using the top five separated local peaks per semantic corner.</strong> On existing Court A diagnostic views, measure whether any candidate lies near each verified target. Keep ground truth restricted to scoring that diagnostic, not choosing deployable labels or checkpoints. This separates missing landmark representation from an argmax/semantic-selection problem before changing model capacity or training again.</p>
<h2>Per-corner errors, coordinates and movement</h2>
<p>PCK1/PCK5 entries are 0/1 correctness indicators. Native and heatmap coordinates refer to their respective original and 192 x 192 grids. Probability peaks are uncalibrated; raw scores and arrays are in the JSON/NPZ artifacts.</p>
<details><summary>Expand all 72 per-corner measurements</summary><table><tr><th>Run / condition</th><th>Semantic role</th><th>Error px</th><th>NME</th><th>PCK1/5</th><th>Native peak xy</th><th>Heatmap peak xy</th><th>Movement px</th></tr>__CORNERS__</table></details>
<h2>Artifacts and integrity</h2>
<ul><li><a href="reviewed_masks/inference/metrics.json">All 18 results and per-corner metrics</a>; <a href="summary.json">comparison summary and geometry diagnostics</a>.</li>
<li><a href="reviewed_masks/inference/ON_all_conditions.jpg">ON all conditions</a>; <a href="reviewed_masks/inference/OFF_all_conditions.jpg">OFF all conditions</a>.</li>
<li><a href="reviewed_masks/inference/ON_heatmaps.png">ON heatmaps</a>; <a href="reviewed_masks/inference/OFF_heatmaps.png">OFF heatmaps</a>; <a href="reviewed_masks/inference/heatmaps.npz">raw probability heatmaps</a>.</li>
<li><a href="reviewed_masks/inference/execution_checks.json">Frozen-weight/original-output checks</a>; <a href="verification.json">mask/preservation/unit checks</a>.</li></ul>
<p>New code is isolated in tools/court_registration_v2/run_player_masking_sensitivity.py, tools/court_registration_v2/report_player_masking.py and tests/court_registration_v2/test_player_masking.py. Existing annotation JSONs, source image, checkpoints, readiness gates and teammate modules remain unchanged. No training, commits or pushes.</p>
</html>'''
    for key,value in {'__CONTROLS__':control_table,'__METRICS__':table,'__CORNERS__':per_corner}.items():html=html.replace(key,value)
    (base/'report.html').write_text(html,encoding='utf-8')
    print('Saved report, comparison visuals and all-condition summary')


if __name__=='__main__':main()
