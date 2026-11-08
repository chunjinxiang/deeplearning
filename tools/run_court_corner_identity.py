"""Small no-training identity experiment with separate prediction/evaluation.

Run prepare, predict, evaluate as separate processes. The prediction process
reads only a whitelisted input manifest, never the benchmark's labels or cues.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
from io import BytesIO
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from courtvision.mask_geometry import extract_paint,extract_court_lines,homography_checks
from courtvision.corner_identity import CONFIG,infer_identity

OUT=ROOT/'outputs/court_corner_identity_20261108'
BENCH=ROOT/'outputs/court_mask_geometry_benchmark_20261108'


def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_input(row,include_mask=True):
    if row['mask_type']=='explicit_lines':
        rgb=np.array(Image.open(ROOT/row['image_path']).convert('RGB'))
        mask=np.array(Image.open(ROOT/row['mask_path'])) if include_mask else None
    else:
        with zipfile.ZipFile(ROOT/row['archive']) as z:
            rgb=np.array(Image.open(BytesIO(z.read(row['archive_member']))).convert('RGB'))
            split=row['archive_member'].split('/')[0]
            coco=json.loads(z.read(f'{split}/_annotations.coco.json')) if include_mask else None
        mask=None
        if include_mask:
            image=next(x for x in coco['images'] if f"{split}/{x['file_name']}"==row['archive_member'])
            mask=np.zeros(rgb.shape[:2],np.uint8)
            for a in coco['annotations']:
                if a['image_id']==image['id'] and a['category_id']==2:
                    for poly in a['segmentation']:
                        points=np.asarray(poly,np.float32).reshape(-1,2)
                        if len(points)>=3:cv2.fillPoly(mask,[np.round(points).astype(np.int32)],1)
    actual=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    if actual!=row['image_pixel_sha256']:raise ValueError('image identity mismatch')
    return rgb,mask


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    bench=json.loads((BENCH/'benchmark_manifest.json').read_text())
    parity=json.loads((OUT/'native_parity_verification.json').read_text())
    allowed=('id','mask_type','archive','archive_member','image_path','mask_path','image_pixel_sha256','width','height')
    rows=[]
    for entry in bench['images']:
        row={k:entry[k] for k in allowed if k in entry}
        evidence='unknown'
        if row['mask_type']=='binary_paint':
            with zipfile.ZipFile(ROOT/row['archive']) as z:
                readme='\n'.join(z.read(n).decode('utf8',errors='replace') for n in z.namelist() if 'README' in n)
            if 'horizontal flip' in readme:
                evidence='unknown_per_image_flip_after_augmentation'
            elif 'No image augmentation techniques were applied' in readme:
                evidence='no_reflection_declared_in_export'
        elif (entry.get('original_recording_or_source')=='IMG_3110.MOV' and parity['unreflected_pixel_match']
              and parity.get('reference_pixel_sha256')==row['image_pixel_sha256']):
            evidence='native_video_pixel_match'
        row['reflection_provenance']=evidence;rows.append(row)
    dump('automatic_inputs.json',dict(inputs=rows,contract='No coordinate GT, visibility labels, manual cues, court groups, or per-image identity rules.'))
    dump('config.json',dict(**CONFIG,geometry_method='fixed polygon; explicit line extraction unchanged',
          methods=['A_GT_masks_oracle_orientation','B_GT_masks_RGB_automatic_identity'],
          caveat='B is automatic geometry/identity CONDITIONAL on supplied GT masks, not an image-to-mask CNN evaluation.',
          thresholds_tuned_on_benchmark=False,training=False))
    protected=list(json.loads((BENCH/'protected_inputs.json').read_text()))
    protected += [p.relative_to(ROOT).as_posix() for p in BENCH.rglob('*') if p.is_file()]
    protected += ['courtvision/mask_geometry.py','tools/benchmark_court_mask_geometry.py',
                  'tools/report_court_mask_geometry.py','courtvision/basic_detector.py','courtvision/core.py',
                  'courtvision/hoop_recovery.py']
    dump('protected_inputs.json',{p:sha(ROOT/p) for p in protected})
    refs=[]
    for p in (ROOT/'outputs/integration/hoops').rglob('hoop.json'):
        r=json.loads(p.read_text());refs.append(dict(path=p.relative_to(ROOT).as_posix(),source=r.get('source'),video=r.get('video_sha256'),reference_frame=r.get('reference_frame')))
    config=json.loads((ROOT/'configs/hoop_crop_candidate_v1.json').read_text())
    dump('detector_audit.json',dict(configured_basketball_checkpoint=config['model'],checkpoint_exists=(ROOT/config['model']).exists(),
         basic_detector_classes=['player','sports ball'],basic_detector_has_hoop=False,
         saved_hoop_references=refs,reused_references=False,
         reason='Manual-rim-initialized references and different video frames are not automatic basket detections for these images.',
         other_models='Existing Nolan court pose / KaliCalib outputs are not matched hoop detections for this benchmark; no model was retrained or substituted.'))
    print(f'Prepared {len(rows)} sanitized image/mask inputs. No GT is passed into prediction.')


def predict():
    # Deliberately do NOT open BENCH/benchmark_manifest.json in this process.
    rows=json.loads((OUT/'automatic_inputs.json').read_text())['inputs']
    predictions=[]
    for row in rows:
        rgb,mask=load_input(row)
        if row['mask_type']=='binary_paint':
            geometry=extract_paint(mask,'polygon')
            pred=infer_identity(rgb,geometry,row['reflection_provenance'])
        else:
            geometry=extract_court_lines(mask,a_direction=None)
            # Geometry point layout is [base/lane0, FT/lane0, FT/lane1, base/lane1].
            pred=infer_identity(rgb,geometry,row['reflection_provenance'],explicit_baseline_edge=3)
        predictions.append(dict(id=row['id'],mask_type=row['mask_type'],geometry=geometry,automatic=pred))
        print(row['id'],pred['status'],pred['reason'],flush=True)
    dump('automatic_predictions.json',predictions)
    dump('prediction_provenance.json',dict(input_sha256=sha(OUT/'automatic_inputs.json'),
          config_sha256=sha(OUT/'config.json'),module_sha256=sha(ROOT/'courtvision/corner_identity.py'),
          predictions_sha256=sha(OUT/'automatic_predictions.json'),
          label_files_opened=False,manual_orientation_cues_used=False,cnn_training=False))


def predict_image():
    """True RGB-only pass with the existing checkpoint; no GT mask is read."""
    import torch
    import torch.nn.functional as F
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
    torch.set_num_threads(4)
    checkpoint=ROOT/'models/court_segmentation/deeplabv3_best.pth'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=3,aux_loss=False)
    model.load_state_dict(state,strict=True);model.eval()
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1);std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    rows=json.loads((OUT/'automatic_inputs.json').read_text())['inputs'];predictions=[]
    (OUT/'predicted_masks').mkdir(exist_ok=True)
    for row in rows:
        rgb,_=load_input(row,include_mask=False)
        t=torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None]/255
        t=(F.interpolate(t,size=(384,384),mode='bilinear',align_corners=False)-mean)/std
        with torch.inference_mode():
            probability=torch.sigmoid(model(t)['out'])[:,1:2]
            probability=F.interpolate(probability,size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0].numpy()
        # Existing notebook's selected validation threshold; no new search.
        mask=(probability>=.2).astype(np.uint8)
        geometry=extract_paint(mask,'polygon')
        pred=infer_identity(rgb,geometry,row['reflection_provenance'])
        path=f"predicted_masks/{row['id']}.png";Image.fromarray(mask*255).save(OUT/path)
        predictions.append(dict(id=row['id'],mask_type='binary_paint',geometry=geometry,automatic=pred,predicted_mask_path=path))
        print('RGB-only',row['id'],pred['status'],pred['reason'],flush=True)
    dump('image_only_predictions.json',predictions)
    dump('image_only_provenance.json',dict(checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(checkpoint),
         preprocessing='Existing notebook: 384x384 bilinear stretch, RGB/255, ImageNet normalization; channel 1 paint',
         threshold=.2,threshold_source='Existing segmentation notebook validation choice; no tuning in this experiment',
         torch_version=torch.__version__,device='cpu',strict_state_load=True,
         source_masks_read=False,ground_truth_labels_read=False,manual_orientation_used=False,training=False,
         caveat='Existing checkpoint trained on broadcast archive; selected broadcast frames are development/training overlap, not independent evaluation.',
         predictions_sha256=sha(OUT/'image_only_predictions.json')))


def oracle(geometry,gt):
    named={k:None for k in 'ABCD'}
    visible=[i for i,k in enumerate('ABCD') if gt[k]['state']=='visible' and gt[k]['xy'] is not None]
    if not geometry['accepted'] or not visible:return named,None
    p=np.asarray(geometry['points'])
    def cost(order):
        return sum(np.linalg.norm(p[order[i]]-gt['ABCD'[i]]['xy']) if geometry['supported'][order[i]] else 1e6 for i in visible)
    order=min(itertools.permutations(range(4)),key=cost)
    named={k:p[i].tolist() if geometry['supported'][i] else None for k,i in zip('ABCD',order)}
    return named,order


def evaluate_points(pred,gt,shape):
    visible=[k for k in 'ABCD' if gt[k]['state']=='visible' and gt[k]['xy'] is not None]
    diagonal=np.hypot(*shape)
    errors={k:float(np.linalg.norm(np.asarray(pred[k])-gt[k]['xy'])) for k in visible if pred[k] is not None}
    fp=[k for k in 'ABCD' if gt[k]['state']=='not_visible' and pred[k] is not None]
    hits1=sum(v<=.01*diagonal for v in errors.values());hits5=sum(v<=.05*diagonal for v in errors.values())
    full=len(visible)==4;complete=all(pred[k] is not None for k in 'ABCD');swaps=None
    if full and complete:
        p=np.array([pred[k] for k in 'ABCD']);g=np.array([gt[k]['xy'] for k in 'ABCD'])
        match=min(itertools.permutations(range(4)),key=lambda order:np.linalg.norm(p-g[list(order)],axis=1).sum())
        swaps=sum(i!=j for i,j in enumerate(match))
    return dict(visible_gt=visible,not_visible_gt=[k for k in 'ABCD' if gt[k]['state']=='not_visible'],
          errors_pixels=errors,diagonal_pixels=float(diagonal),nme=float(np.mean(list(errors.values()))/diagonal) if errors else None,
          hits1=int(hits1),hits5=int(hits5),false_positive_landmarks=fp,
          full_gt=full,identity_swaps=swaps,emitted_points=sum(pred[k] is not None for k in 'ABCD'),
          complete_success1=bool(full and complete and hits1==4 and swaps==0),
          complete_success5=bool(full and complete and hits5==4 and swaps==0))


def draw_panel(rgb,mask,geometry,points,gt,title,reason,automatic=None):
    a=rgb.copy();scale=max(a.shape[1]/640,1)
    select=mask>0;a[select]=(a[select]*.82+np.array([70,180,235])*.18).astype(np.uint8)
    if automatic:
        for hyp in automatic['hypotheses']:
            curve=np.asarray(hyp['arc_xy'],dtype=float)
            if np.isfinite(curve).all():
                colour=(255,180,0) if hyp['baseline_edge']==automatic.get('baseline_edge') else (130,130,130)
                cv2.polylines(a,[np.clip(curve,-20000,20000).astype(np.int32)],False,colour,max(1,int(scale)))
        for i,p in enumerate(geometry.get('points',[])):
            cv2.putText(a,f'v{i}',tuple(np.round(p).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.5*scale,(255,220,40),max(1,int(scale)))
    for k in 'ABCD':
        if gt[k]['state']=='visible' and gt[k]['xy'] is not None:
            p=tuple(np.round(gt[k]['xy']).astype(int));cv2.drawMarker(a,p,(30,255,70),cv2.MARKER_CROSS,int(16*scale),max(1,int(2*scale)))
            cv2.putText(a,'GT '+k,(p[0]+4,p[1]-6),cv2.FONT_HERSHEY_SIMPLEX,.45*scale,(30,255,70),max(1,int(scale)))
        if points[k] is not None:
            p=tuple(np.round(points[k]).astype(int));cv2.circle(a,p,int(7*scale),(255,50,210),max(1,int(2*scale)))
            cv2.putText(a,k,(p[0]+4,p[1]+int(16*scale)),cv2.FONT_HERSHEY_SIMPLEX,.5*scale,(255,50,210),max(1,int(scale)))
    im=Image.fromarray(a);im.thumbnail((640,640))
    canvas=Image.new('RGB',(640,im.height+150),'#162533');canvas.paste(im,(0,150));d=ImageDraw.Draw(canvas)
    f=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    import textwrap
    text='\n'.join(textwrap.wrap(title,75)+textwrap.wrap(reason,75)+['GT green crosses; output pink circles; arc hypotheses grey/orange',
                   'GT visibility: '+' '.join(f"{k}:{gt[k]['state']}" for k in 'ABCD')])
    d.multiline_text((8,8),text,font=f,fill='white',spacing=3)
    return canvas


def summarize(rows,mode,mask_type):
    selected=[r for r in rows if r['mask_type']==mask_type]
    evals=[r[mode]['evaluation'] for r in selected]
    visible=sum(len(e['visible_gt']) for e in evals);negative=sum(len(e['not_visible_gt']) for e in evals)
    matched=sum(len(e['errors_pixels']) for e in evals)
    return dict(images=len(selected),verified_label_images=sum(r['verified_labels'] for r in selected),
        visible_gt_points=visible,returned_visible_points=matched,not_visible_gt_points=negative,
        pck1_including_abstentions=sum(e['hits1'] for e in evals)/visible if visible else None,
        pck5_including_abstentions=sum(e['hits5'] for e in evals)/visible if visible else None,
        conditional_pck5=sum(e['hits5'] for e in evals)/matched if matched else None,
        per_keypoint={k:dict(count=sum(k in e['errors_pixels'] for e in evals),
             mean_pixels=float(np.mean([e['errors_pixels'][k] for e in evals if k in e['errors_pixels']])) if any(k in e['errors_pixels'] for e in evals) else None,
             visible_gt_count=sum(k in e['visible_gt'] for e in evals),
             pck1_including_abstentions=sum(k in e['errors_pixels'] and e['errors_pixels'][k]<=.01*e['diagonal_pixels'] for e in evals)/sum(k in e['visible_gt'] for e in evals) if any(k in e['visible_gt'] for e in evals) else None,
             pck5_including_abstentions=sum(k in e['errors_pixels'] and e['errors_pixels'][k]<=.05*e['diagonal_pixels'] for e in evals)/sum(k in e['visible_gt'] for e in evals) if any(k in e['visible_gt'] for e in evals) else None) for k in 'ABCD'},
        full_gt_images=sum(e['full_gt'] for e in evals),complete_success1=sum(e['complete_success1'] for e in evals),
        complete_success5=sum(e['complete_success5'] for e in evals),
        identity_evaluable_images=sum(e['identity_swaps'] is not None for e in evals),
        identity_swap_images=sum((e['identity_swaps'] or 0)>0 for e in evals),identity_swap_points=sum(e['identity_swaps'] or 0 for e in evals),
        false_positive_named_points=sum(len(e['false_positive_landmarks']) for e in evals),
        abstention_images=sum(e['emitted_points']==0 for e in evals),
        emitted_points=sum(e['emitted_points'] for e in evals),
        conditional_nme=float(np.mean([v/e['diagonal_pixels'] for e in evals for v in e['errors_pixels'].values()])) if matched else None)


def evaluate():
    manifest=json.loads((BENCH/'benchmark_manifest.json').read_text());entries={r['id']:r for r in manifest['images']}
    inputs={r['id']:r for r in json.loads((OUT/'automatic_inputs.json').read_text())['inputs']}
    predictions=json.loads((OUT/'automatic_predictions.json').read_text());frozen=sha(OUT/'automatic_predictions.json')
    end_to_end={r['id']:r for r in json.loads((OUT/'image_only_predictions.json').read_text())} if (OUT/'image_only_predictions.json').exists() else {}
    image_only_hash=sha(OUT/'image_only_predictions.json') if end_to_end else None
    (OUT/'comparisons').mkdir(exist_ok=True)
    rows=[]
    for record in predictions:
        ident=record['id'];entry=entries[ident];gt=manifest['diagnostic_ground_truth'][ident]
        rgb,mask=load_input(inputs[ident]);g=record['geometry'];auto=record['automatic']
        op,order=oracle(g,gt);ae=evaluate_points(auto['points'],gt,mask.shape);oe=evaluate_points(op,gt,mask.shape)
        baseline_correct=None
        if order is not None and oe['full_gt'] and auto['baseline_edge'] is not None:
            i=auto['baseline_edge'];baseline_correct={i,(i+1)%4}=={order[0],order[3]}
        row=dict(id=ident,group=entry['group'],mask_type=entry['mask_type'],verified_labels=entry['gt_label_path'] is not None,
                 geometry=g,oracle=dict(points=op,evaluation=oe,order=list(order) if order else None),
                 automatic=dict(**auto,evaluation=ae),accepted_baseline_correct=baseline_correct,
                 geometric_vertices_vs_all_not_visible=bool(g['accepted'] and all(g['supported']) and all(gt[k]['state']=='not_visible' for k in 'ABCD')),
                 source_annotation_changed=False)
        if ident in end_to_end:
            er=end_to_end[ident];row['image_only']=dict(**er['automatic'],evaluation=evaluate_points(er['automatic']['points'],gt,mask.shape),geometry=er['geometry'])
        a=draw_panel(rgb,mask,g,op,gt,ident+' | A: GT masks + oracle orientation','Oracle uses reference labels ONLY in evaluation.')
        b=draw_panel(rgb,mask,g,auto['points'],gt,ident+' | B: automatic identity from RGB/mask',auto['status']+': '+auto['reason'],auto)
        panels=[a,b]
        if ident in end_to_end:
            er=end_to_end[ident];pm=np.array(Image.open(OUT/er['predicted_mask_path']))//255
            panels.append(draw_panel(rgb,pm,er['geometry'],er['automatic']['points'],gt,ident+' | B2: existing CNN mask + automatic identity',er['automatic']['reason'],er['automatic']))
        canvas=Image.new('RGB',(640*len(panels),max(x.height for x in panels)),'#162533')
        for i,panel in enumerate(panels):canvas.paste(panel,(640*i,0))
        name=f'comparisons/{ident}.jpg';canvas.save(OUT/name,quality=95);row['comparison']=name;rows.append(row)
    dump('results.json',rows)
    summary={f'{mode}_{kind}':summarize(rows,mode,kind) for mode in ['oracle','automatic'] for kind in ['binary_paint','explicit_lines']}
    if end_to_end:
        summary.update({f'image_only_source_{kind}':summarize(rows,'image_only',kind) for kind in ['binary_paint','explicit_lines']})
    dump('summary.json',summary)
    groups={}
    for r in rows:groups.setdefault(r['group'],[]).append(r['id'])
    dump('groups.json',dict(groups=groups,no_new_split=True,development_diagnostic=True))
    assert sha(OUT/'automatic_predictions.json')==frozen,'predictions changed during evaluation'
    if end_to_end:assert sha(OUT/'image_only_predictions.json')==image_only_hash
    protected=json.loads((OUT/'protected_inputs.json').read_text())
    changed=[p for p,want in protected.items() if sha(ROOT/p)!=want]
    assert not changed,changed
    dump('integrity.json',dict(unchanged=True,protected_files=len(protected),automatic_predictions_unchanged_during_evaluation=True))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','predict','predict_image','evaluate'])
    globals()[parser.parse_args().stage]()
