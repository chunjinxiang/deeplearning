"""Independent geometry checks; FIBA is tested as a hypothesis, never asserted."""
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.court_registration_v2.research_registration_common import *


def main():
    folder=OUT/'geometry_audit';folder.mkdir(exist_ok=False)
    template=read(ROOT/'data/court_registration_v2/templates/FIBA_2024.json')
    rows=[]
    for r in court_a():
        im=image(r['image_path']);gt=np.array(r['gt']);doc=r['document']
        # Fit only the four reviewed paint corners. Other features are evaluation, not fit.
        H=cv2.getPerspectiveTransform(KALI_PAINT.astype(np.float32),gt.astype(np.float32)).astype(float)
        measured=[];canvas=im.copy()
        curves=[project(p,H) for p in template_curves()]
        for p in curves:draw_polyline(canvas,p,(255,110,40),max(2,im.shape[1]//1000))
        for key,f in doc['features'].items():
            if not (f['confirmed'] and f['state']=='visible' and len(f['pixels'])):continue
            if key in template['points'] and 'paint_' not in key:
                width_m,length_m=template['points'][key]
                expected=project([[length_m*100,1500-width_m*100]],H)[0];target=np.array(f['pixels'][0])
                error=float(np.linalg.norm(expected-target))
                measured.append(dict(feature=key,type='independent_named_point',error_px=error,
                    gt=target.tolist(),fiba_prediction=expected.tolist()))
                cv2.circle(canvas,tuple(np.rint(target).astype(int)),10,(40,255,40),3)
                if np.max(abs(expected))<1e6:
                    cv2.drawMarker(canvas,tuple(np.rint(expected).astype(int)),(20,30,255),cv2.MARKER_CROSS,22,3)
            if key=='end_0.threepoint_arc':
                pts=np.array(f['pixels']);angle=np.linspace(-np.arcsin(660/675),np.arcsin(660/675),2000)
                arc=project(np.c_[157.5+675*np.cos(angle),750+675*np.sin(angle)],H)
                dist=np.linalg.norm(pts[:,None]-arc[None],axis=-1).min(axis=1)
                measured.append(dict(feature=key,type='independent_visible_curve_vertices_to_template_curve',vertices=len(pts),
                    mean_distance_px=float(dist.mean()),maximum_distance_px=float(dist.max()),distances_px=dist.tolist(),
                    limitation='One-way nearest curve distance; no vertex-angle correspondences or missing/occluded geometry invented.'))
                draw_polyline(canvas,pts,(40,255,40),3)
        save_image(folder/f'{r["id"]}_fiba_hypothesis.jpg',canvas)
        rows.append(dict(image_id=r['id'],fitted_landmarks=NAMES,independent_checks=measured,
            court_standard=doc['court'],H_template_cm_to_image=H.tolist(),
            conclusion='Projective compatibility diagnostic only. Four fitted corners cannot verify FIBA dimensions; metric status remains unknown.'))
    write(folder/'fiba_compatibility.json',rows)
    # Preserve failed raw estimates as clearly marked visual evidence, never accepted outputs.
    by_id={r['id']:r for r in court_a()};kali=read(OUT/'kalicalib/results.json');failures=[]
    for r in kali:
        if r['scope']!='permitted_court_A':continue
        cause=''
        if r['plane_points']<4:cause='fewer_than_four_plane_classes'
        elif r['raw_ransac_H_template_cm_to_native'] is None:cause='degenerate_or_inconsistent_grid_correspondences'
        elif r['ransac_inliers']<=5:cause='camera_conversion_requires_more_than_five_inliers'
        else:cause='camera_projection_check_rejected_or_camera_solve_failed'
        failures.append(dict(model=r['model'],image_id=r['image_id'],cause=cause,official_message=r['official_messages'],
            raw_estimate_metrics=r['raw_homography_paint_metrics'],accepted=False))
        if r['raw_ransac_H_template_cm_to_native'] is not None:
            H=np.array(r['raw_ransac_H_template_cm_to_native']);sample=by_id[r['image_id']]
            overlay(image(sample['image_path']),project(KALI_PAINT,H),sample['gt'],
                r['model']+' | REJECTED raw RANSAC candidate; NOT calibration',
                folder/f'{r["model"]}_{r["image_id"]}_rejected_raw.jpg',[project(p,H) for p in template_curves()])
    write(folder/'kalicalib_failure_reasons.json',failures)
    # Compare unchanged older ResNet results; no extra holdout inference required.
    sources={
        'ON':ROOT/'outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/result.json',
        'OFF':ROOT/'outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation/result.json'}
    resnet={}
    sample=by_id['phase3a_random_f000666'];im=image(sample['image_path'])
    for name,path in sources.items():
        doc=read(path);selected=doc['diagnostic_holdout']['selected']['images'][0]
        pred=np.array(selected['predictions']);score=metrics(pred,sample['gt'],im.shape)
        resnet[name]=dict(source=str(path),image_id=sample['id'],predictions=pred.tolist(),metrics=score,
            note='Frozen earlier experiment; held out from its four-image diagnostic run but previously used in separate memorization. Not untouched test.')
        overlay(im,pred,sample['gt'],f'ResNet18 augmentation {name} | original different-viewpoint holdout',folder/f'resnet_{name}_random666.jpg',[])
    write(folder/'resnet_previous_holdout.json',resnet)
    print('Geometry audit written',flush=True)


if __name__=='__main__':main()
