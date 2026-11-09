"""Local registration diagnostic for the reviewed test1 seed. No labels overwritten."""
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,read_image,save_png,validate,digest
from courtvision.court_registration_v2.court_plane_registration import red_floor_mask,fit_static_plane,project,bootstrap_uncertainty,boundary_evidence
from courtvision.court_registration_v2.workflow_policy import require_active

OUT=ROOT/'outputs/court_registration_v2/test1_seed_propagation_20261109'
# Inspected exclusion boxes on the 1920x1080 overview, multiplied by two to native resolution.
# These are obstacle masks, not new landmark labels or orientation hints.
BOXES={0:[(850,105,1010,375),(955,595,1100,855)],
       52:[(845,140,1015,422),(975,465,1085,690)],
       86:[(815,215,1035,585)],
       137:[(675,250,1015,720)]}


def main():
    cv2.setNumThreads(4)
    for path,sha in read_json(OUT/'protected_before.json').items():
        if digest(path)!=sha:raise ValueError('Source data changed since this pilot began; preserve prior outputs and start a new run.')
    entries=read_json(DATA/'batches/phase3b_five_videos_20261109/manifest_test1.json')['images']
    doc=read_json(DATA/'annotations/phase3b_test1_f000000.json');validate(doc,check_image=True)
    assert doc['review_status'] in ('reviewed','verified') and doc['reviewer'] and doc['orientation']['confirmed']
    images={};masks={}
    for e in entries:
        require_active(e,'Court-plane diagnostic');f=e['frame_index'];im=read_image(e['path']);images[f]=im
        masks[f]=red_floor_mask(im,[[2*v for v in b] for b in BOXES[f]])
        overlay=im.copy();overlay[masks[f]==0]=(overlay[masks[f]==0]*.18).astype(np.uint8)
        save_png(OUT/f'f{f:03d}_static_mask.png',masks[f]);save_png(OUT/f'f{f:03d}_mask_preview.png',cv2.resize(overlay,(1920,1080)))
    write_json(OUT/'mask_provenance.json',dict(method='red court component; eroded perimeter; visually inspected obstacle boxes on BOTH views',
        native_exclusion_boxes={str(k):[[2*v for v in b] for b in boxes] for k,boxes in BOXES.items()},
        excluded='grass, background, fence, hoop/backboard/pole, player and held ball',
        note='Hand-inspected exclusion ROIs are not court landmark labels. Floor cast shadows may remain; robust floor consistency checks still apply.'))
    results=[]
    for f in (52,86,137):
        reg=fit_static_plane(images[0],images[f],masks[0],masks[f]);print(f,{k:v for k,v in reg.items() if k not in ('H','source_inliers','target_inliers')},flush=True)
        features={}
        if reg['accepted']:
            H=np.asarray(reg['H']);canvas=images[f].copy()
            for key,feature in doc['features'].items():
                if not(feature['state']=='visible' and feature['confirmed'] and feature['pixels']):continue
                points=project(feature['pixels'],H);u=bootstrap_uncertainty(reg,feature['pixels'])
                evidence=boundary_evidence(feature['pixels'],H,images[f],masks[f])
                reasons=[]
                if max(u)>3:reasons.append('bootstrap_uncertainty_over_3px')
                if evidence['inside_fraction']<1:reasons.append('partly_out_of_frame')
                if evidence['static_visible_fraction']<1:reasons.append('occlusion_or_excluded_region')
                if evidence['edge_within_4px_fraction']<.90:reasons.append('boundary_alignment_requires_review')
                features[key]=dict(candidate_pixels=points.tolist(),accepted=not reasons,reasons=reasons,bootstrap_p95_px=u.tolist(),**evidence)
                color=(30,220,30) if not reasons else (0,140,255)
                pi=np.clip(np.round(points),-10000,10000).astype(np.int32)
                if len(pi)>1:cv2.polylines(canvas,[pi],False,color,2,cv2.LINE_AA)
                else:cv2.circle(canvas,tuple(pi[0]),10,color,2,cv2.LINE_AA)
            save_png(OUT/f'f{f:03d}_candidate_overlay_native.png',canvas)
            save_png(OUT/f'f{f:03d}_candidate_overlay.png',cv2.resize(canvas,(1920,1080)))
        results.append(dict(target_frame=f,registration=reg,features=features))
        write_json(OUT/'registration_diagnostic.json',results)
        print('feature decisions',f,[(k,v['accepted'],v['reasons'],round(v['edge_within_4px_fraction'],3)) for k,v in features.items()],flush=True)


if __name__=='__main__':main()
