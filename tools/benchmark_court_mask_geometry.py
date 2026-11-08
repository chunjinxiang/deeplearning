"""Small ground-truth-mask benchmark. No training; no source data writes.

The assistant reviewed selection/orientation metadata is separated from the
existing human-reviewed coordinate labels. Model-free geometry never reads GT.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from courtvision.mask_geometry import extract_paint, assign_paint_identity, extract_court_lines, homography_checks

RELEASE=ROOT/'data/court_landmark_training/expanded75_20261108'
AUDIT=ROOT/'outputs/court_segmentation_audit_20261108'
# Chosen by scene/label availability before computing any new benchmark metric.
# Coarse cues transcribe the reviewed physical identities after RGB inspection.
# They are assistance, not a blind identity test. Coordinate GT is never passed
# into geometry extraction, line fitting or the semantic assignment function.
SELECTION={
    0: ('blue/yellow painted outdoor court; clear area contrast',[180,337],[1,0]),
    10: ('oblique green court; faint lines and pole shadow',[160,420],[0,-1]),
    12: ('opposite oblique green-court view',[345,385],[1,0]),
    14: ('near-frontal green court; severe perspective foreshortening',[320,358],[1,0]),
    15: ('darkened/noisy green court; black augmentation borders',[308,403],[1,0]),
    17: ('cropped green court; reviewed C not visible',[315,338],[1,0]),
    19: ('reversed green-court viewpoint; augmentation shear/noise',[450,462],[0,1]),
    30: ('grey asphalt; weak paint contrast and people in scene',[145,270],[0,-1]),
    31: ('grey asphalt from reversed view; edge crop',[504,167],[0,1]),
    32: ('grey asphalt with paint near top boundary',[60,125],[0,-1]),
    142: ('3x3-style outdoor court with grey paint',[176,445],[1,0]),
    146: ('low-resolution multicolour court; all four reviewed not_visible',None,None),
    148: ('low-resolution blue court; all four reviewed not_visible',None,None),
    149: ('elevated colourful small court; unknown dimensions',[162,251],[1,0]),
}
BROADCAST={
    'broadcast_v1/train/0':('players occlude paint boundaries; source mask fills through players',[100,420],[0,-1]),
    'broadcast_v1/train/3':('baseline clipped outside image; two apparent corners are clipping artifacts',None,None),
    'broadcast_v1/train/1':('visible paint missing from segmentation annotation; not a true negative',None,None),
}
CONFIG=dict(epsilon=.02,border_fraction=.01,minimum_area_fraction=.001,
            minimum_triangle_fraction=.0001,minimum_quad_mask_iou=.8,
            boundary_fit='Huber; contour support in middle 80 percent of each side',
            nme_denominator='original exported image diagonal',pck_thresholds=[.01,.05],
            selection='14 existing reviewed examples + 3 qualitative broadcast challenges + 2 local line diagnostics',
            automatic_identity_policy='abstain without independent semantic orientation evidence',
            training=False,parameter_search=False)


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pixel_hash(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def load_archive_image(record,archives):
    path=ROOT/archives[record['archive']]['path']
    with zipfile.ZipFile(path) as z:
        rgb=np.array(Image.open(BytesIO(z.read(record['file']))).convert('RGB'))
        coco=json.loads(z.read(f"{record['split']}/_annotations.coco.json"))
    mask=np.zeros(rgb.shape[:2],np.uint8)
    for a in coco['annotations']:
        if a['image_id']!=record['image_id'] or a['category_id']!=2:continue
        for poly in a['segmentation']:
            p=np.asarray(poly,np.float32).reshape(-1,2)
            if len(p)>=3:cv2.fillPoly(mask,[np.round(p).astype(np.int32)],1)
    return rgb,mask


def evaluate(named,gt,shape,geometry):
    diagonal=float(np.hypot(*shape))
    errors={};hits5=0;hits1=0;negative_predictions=[]
    visible=[k for k in 'ABCD' if gt[k]['state']=='visible' and gt[k]['xy'] is not None]
    for k in 'ABCD':
        p=named.get(k)
        if p is not None and k in visible:
            error=float(np.linalg.norm(np.asarray(p)-gt[k]['xy']));errors[k]=error
            hits5+=error<=.05*diagonal;hits1+=error<=.01*diagonal
        elif p is not None and gt[k]['state']=='not_visible':negative_predictions.append(k)
    full_gt=len(visible)==4
    complete=all(named.get(k) is not None for k in 'ABCD')
    identity=None;best_order=None
    if full_gt and complete:
        p=np.array([named[k] for k in 'ABCD']);g=np.array([gt[k]['xy'] for k in 'ABCD'])
        best_order=min(itertools.permutations(range(4)),key=lambda ix:np.linalg.norm(p-g[list(ix)],axis=1).sum())
        identity=int(sum(i!=j for i,j in enumerate(best_order)))
    reference={k:gt[k]['xy'] if k in visible else None for k in 'ABCD'}
    homography=homography_checks(named,shape,reference)
    full_success=bool(full_gt and complete and hits5==4 and identity==0 and homography.get('numerically_valid'))
    all_not_visible=all(gt[k]['state']=='not_visible' for k in 'ABCD')
    geometric_four=bool(geometry['accepted'] and all(geometry['supported']))
    if all_not_visible and geometric_four:
        status='UNSAFE_GEOMETRY: four mask corners despite all GT not_visible'
    elif full_success:
        status='PASS_5_PERCENT: with human orientation assistance'
    elif full_gt:
        status='FAIL: incomplete / inaccurate / identity / geometry'
    elif visible:
        status=('PARTIAL_PASS: supported visible points; no homography' if len(errors)==len(visible) and hits5==len(visible) and not negative_predictions
                else 'PARTIAL_FAIL: visible points withheld or inaccurate; no homography')
    else:
        status='UNSCORED: no independently verified coordinate labels'
    return dict(errors_pixels=errors,visible_gt_count=len(visible),evaluated_point_count=len(errors),
                nme=float(np.mean(list(errors.values()))/diagonal) if errors else None,
                hits5=int(hits5),hits1=int(hits1),identity_mistakes=identity,
                best_evaluation_only_identity_match=list(best_order) if best_order else None,
                predicted_not_visible=negative_predictions,full_gt=full_gt,
                four_geometric_candidates=geometric_four,full_success5=full_success,
                full_success1=bool(full_success and hits1==4),homography=homography,status=status)


def paint_overlay(rgb,mask,geometry,named,gt,entry,result):
    a=rgb.copy();h,w=a.shape[:2];factor=max(1,w/640)
    if mask.ndim==2:
        select=(mask>0) if entry['mask_type']=='binary_paint' else (mask==3)|(mask==4)|(mask==2)
        a[select]=(a[select]*.8+np.array([70,170,230])*.2).astype(np.uint8)
    for line in geometry.get('lines',[]):
        line=np.array(line);direction=np.array([line[1],-line[0]]);center=-line[2]*line[:2]
        p1=tuple(np.round(center-direction*10000).astype(int));p2=tuple(np.round(center+direction*10000).astype(int))
        cv2.line(a,p1,p2,(255,215,40),max(1,int(factor)))
    for i,p in enumerate(geometry.get('points',[])):
        if not geometry['supported'][i]:
            cv2.drawMarker(a,tuple(np.round(p).astype(int)),(255,70,70),cv2.MARKER_TILTED_CROSS,int(16*factor),max(1,int(2*factor)))
        elif not any(v is not None for v in named.values()):
            pp=tuple(np.round(p).astype(int));cv2.circle(a,pp,int(7*factor),(30,220,255),max(1,int(2*factor)))
            cv2.putText(a,f'U{i+1}',(pp[0]+6,pp[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.5*factor,(30,220,255),max(1,int(factor)))
    if not geometry['accepted']:
        for p in geometry.get('attempted_points',[]):
            cv2.drawMarker(a,tuple(np.round(p).astype(int)),(255,70,70),cv2.MARKER_TILTED_CROSS,int(16*factor),max(1,int(2*factor)))
    for name in 'ABCD':
        if gt[name]['state']=='visible' and gt[name]['xy'] is not None:
            p=tuple(np.round(gt[name]['xy']).astype(int))
            cv2.drawMarker(a,p,(30,255,70),cv2.MARKER_CROSS,int(16*factor),max(1,int(2*factor)))
            cv2.putText(a,f'GT {name}',(p[0]+5,p[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.45*factor,(30,255,70),max(1,int(factor)))
        if named.get(name) is not None:
            p=tuple(np.round(named[name]).astype(int));cv2.circle(a,p,int(7*factor),(255,50,220),max(1,int(2*factor)))
            cv2.putText(a,name,(p[0]+5,p[1]+int(15*factor)),cv2.FONT_HERSHEY_SIMPLEX,.55*factor,(255,50,220),max(1,int(factor)))
    if entry.get('orientation_cue'):
        hint=np.array(entry['orientation_cue']['baseline_hint_xy']);direction=np.array(entry['orientation_cue']['toward_A'])
        cv2.arrowedLine(a,tuple(hint.astype(int)),tuple((hint+direction*30).astype(int)),(0,255,255),max(1,int(2*factor)))
    f=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',int(15*factor))
    lines=[f"{entry['id']} | {geometry['method']} | {entry['mask_type']}",
           result['status'],geometry['reason'],
           'Green +: reviewed GT | pink: assisted named output | yellow: lines | red X: withheld',
           'Cyan arrow: HUMAN orientation cue. Mask-only identity remains unresolved.',
           'GT states: '+' '.join(f"{k}={gt[k]['state']}" for k in 'ABCD')]
    wrapped=[]
    for text in lines:
        current=''
        for word in text.split():
            trial=(current+' '+word).strip()
            if current and f.getlength(trial)>w-16:
                wrapped.append(current);current=word
            else:current=trial
        wrapped.append(current)
    banner_h=int((10+19*len(wrapped))*factor)
    canvas=Image.new('RGB',(w,h+banner_h),'#182331');canvas.paste(Image.fromarray(a),(0,banner_h))
    d=ImageDraw.Draw(canvas)
    for i,text in enumerate(wrapped):d.text((8,int((4+i*19)*factor)),text,font=f,fill='white')
    return canvas


def summarize(results):
    summaries={}
    for method in sorted({r['method'] for r in results}):
        rows=[r for r in results if r['method']==method]
        per_key={};norm=[];visible=0;hits5=0;hits1=0
        for name in 'ABCD':
            vals=[r['evaluation']['errors_pixels'][name] for r in rows if name in r['evaluation']['errors_pixels']]
            per_key[name]=dict(count=len(vals),mean_pixels=float(np.mean(vals)) if vals else None,max_pixels=max(vals) if vals else None)
        for r in rows:
            e=r['evaluation'];visible+=e['visible_gt_count'];hits5+=e['hits5'];hits1+=e['hits1']
            norm.extend(error/np.hypot(*r['shape']) for error in e['errors_pixels'].values())
        group_values=defaultdict(list)
        for r in rows:
            if r['evaluation']['nme'] is not None:group_values[r['group']].append(r['evaluation']['nme'])
        matched=sum(v['count'] for v in per_key.values())
        summaries[method]=dict(images=len(rows),full_gt_images=sum(r['evaluation']['full_gt'] for r in rows),
             full_success5=sum(r['evaluation']['full_success5'] for r in rows),full_success1=sum(r['evaluation']['full_success1'] for r in rows),
             per_landmark=per_key,visible_gt_points=visible,evaluated_points=matched,
             nme=float(np.mean(norm)) if norm else None,
             pck5_including_abstentions=hits5/visible if visible else None,pck1_including_abstentions=hits1/visible if visible else None,
             conditional_pck5=hits5/matched if matched else None,
             identity_evaluable_images=sum(r['evaluation']['identity_mistakes'] is not None for r in rows),
             identity_error_images=sum((r['evaluation']['identity_mistakes'] or 0)>0 for r in rows),
             identity_error_points=sum(r['evaluation']['identity_mistakes'] or 0 for r in rows),
             group_macro_nme=float(np.mean([np.mean(v) for v in group_values.values()])) if group_values else None,
             group_nme={k:float(np.mean(v)) for k,v in group_values.items()},
             status_counts=dict(Counter(r['evaluation']['status'] for r in rows)))
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/court_mask_geometry_benchmark_20261108')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Benchmark artifacts must be under outputs/')
    out.mkdir(parents=True,exist_ok=True)
    for folder in ['binary_paint','explicit_lines']:(out/folder).mkdir(exist_ok=True)
    # Snapshot every source selected later plus all previously audited protected files.
    paths=[ROOT/p for p in json.loads((AUDIT/'protected_inputs.json').read_text())]
    paths.extend(p for p in RELEASE.rglob('*') if p.is_file())
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    records={r['key']:r for r in json.loads((AUDIT/'images.json').read_text())}
    archives=json.loads((AUDIT/'archives.json').read_text())
    overlaps={r['image_id']:r for r in json.loads((AUDIT/'keypoint_release_overlap.json').read_text())}
    manifest=[];payloads={};template=None
    for im in json.loads((RELEASE/'manifest.json').read_text())['images']:
        cid=im['source'].get('candidate_id')
        if cid not in SELECTION or im['image_id'] not in overlaps:continue
        note,hint,direction=SELECTION[cid];record=records[overlaps[im['image_id']]['segmentation_matches'][0]]
        rgb,mask=load_archive_image(record,archives)
        release_rgb=np.array(Image.open(RELEASE/im['file']).convert('RGB'))
        assert np.array_equal(rgb,release_rgb),'pixel identity mismatch'
        lp=RELEASE/'labels'/f"{im['image_id']}.json";label=json.loads(lp.read_text())
        assert label['review_status']=='reviewed'
        current_template={k['id']:k['court_xy'] for k in label['landmark_schema']['landmarks']}
        if template is None:template=current_template
        assert current_template==template,'inconsistent CourtVision landmark definitions'
        cue=dict(baseline_hint_xy=hint,toward_A=direction,review='assistant RGB visual review; coarse manual semantic assistance') if hint else None
        entry=dict(id=f'photo_{cid:03d}',image_id=im['image_id'],selection_note=note,mask_type='binary_paint',
             archive=archives[record['archive']]['path'],archive_member=record['file'],archive_image_key=record['key'],
             original_source=im['source'],original_split=record['split'],prior_keypoint_split=overlaps[im['image_id']]['keypoint_split'],
             group=im['court_group'],original_recording_or_source=record['origin'],
             image_pixel_sha256=pixel_hash(rgb),width=rgb.shape[1],height=rgb.shape[0],
             gt_label_path=lp.relative_to(ROOT).as_posix(),gt_label_sha256=sha(lp),gt_review_status='existing reviewed human annotations',
             geometry_review=label.get('geometry_review'),orientation_cue=cue,
             annotation_lineage='Earlier keypoint candidates were derived from segmentation contours, then manually reviewed/corrected; not independent annotation origin.',
             diagnostic_split='development_only',future_training_policy='reserve source/court and all sibling variants if used for future evaluation')
        gt={k['id']:dict(state=k['state'],xy=k['xy']) for k in label['landmarks']}
        manifest.append(entry);payloads[entry['id']]=(rgb,mask,gt)
    assert len(manifest)==14
    for key,(note,hint,direction) in BROADCAST.items():
        r=records[key];rgb,mask=load_archive_image(r,archives)
        entry=dict(id='broadcast_'+key.rsplit('/',1)[-1],selection_note=note,mask_type='binary_paint',
             archive=archives[r['archive']]['path'],archive_member=r['file'],archive_image_key=key,
             group=r['recording_group'],original_recording_or_source=r['recording_group'],original_frame_origin=r['origin'],
             image_pixel_sha256=pixel_hash(rgb),width=rgb.shape[1],height=rgb.shape[0],
             gt_review_status='assistant visual scene review only; no verified coordinate ground truth',
             gt_label_path=None,orientation_cue=dict(baseline_hint_xy=hint,toward_A=direction) if hint else None,
             diagnostic_split='development_only',future_training_policy='reserve complete recording and court family')
        manifest.append(entry);payloads[entry['id']]=(rgb,mask,{k:dict(state='unverified',xy=None) for k in 'ABCD'})
    for folder in ['court_segmentation_pilot','court_segmentation_IMG3110_323s']:
        p=ROOT/'data/court_mapping'/folder;ip=next((p/'images').glob('*.png'));mp=p/'masks/calibration_mask.png'
        rgb=np.array(Image.open(ip).convert('RGB'));mask=np.array(Image.open(mp));gt={k:dict(state='unverified',xy=None) for k in 'ABCD'}
        calibration=None
        if folder.endswith('IMG3110_323s'):
            cp=ROOT/'data/court_mapping/H_court_IMG3110.json';calibration=json.loads(cp.read_text())
            assert [rgb.shape[1],rgb.shape[0]]==[calibration['image_resolution']['width'],calibration['image_resolution']['height']]
            reference=np.array(Image.open(ROOT/calibration['calibration_image']).convert('RGB'))
            assert np.array_equal(reference,rgb),'calibration pixel frame mismatch'
            gt={k:dict(state='visible',xy=xy) for k,xy in zip(calibration['point_order'],calibration['source_points'])}
            assert np.allclose(calibration['destination_points'],[template[k] for k in calibration['point_order']])
        entry=dict(id=folder,mask_type='explicit_lines',selection_note='separate same-court native-resolution CVAT diagnostic',
             image_path=ip.relative_to(ROOT).as_posix(),mask_path=mp.relative_to(ROOT).as_posix(),
             image_pixel_sha256=pixel_hash(rgb),width=rgb.shape[1],height=rgb.shape[0],
             group='courtvision_local_physical_court',original_recording_or_source='IMG_3110.MOV' if calibration else 'local_pilot_source_recording_unverified',
             timestamp_seconds=324 if calibration else None,
             gt_label_path='data/court_mapping/H_court_IMG3110.json' if calibration else None,
             gt_review_status='existing interactive manual calibration' if calibration else 'no independent verified coordinate ground truth',
             orientation_cue=None,a_side_direction=[0,-1],diagnostic_split='development_only',
             future_training_policy='same physical court across all recordings/angles must remain grouped')
        manifest.append(entry);payloads[entry['id']]=(rgb,mask,gt)
    manifest.sort(key=lambda r:r['id'])
    dump(out/'config.json',CONFIG)
    dump(out/'benchmark_manifest.json',dict(schema='courtvision_paint_abcd_v1',template_xy=template,
         template_source='existing reviewed label schemas; cross-checked against local calibration destinations',
         definitions='A/D baseline, B/C free-throw, AB/CD lane sides; template left/right is not screen left/right',
         labels_copied_for_diagnostics_only=True,training_splits_unchanged=True,images=manifest,
         diagnostic_ground_truth={key:value[2] for key,value in payloads.items()}))
    results=[];gallery=[]
    for entry in manifest:
        rgb,mask,gt=payloads[entry['id']]
        for method in (['polygon','boundary_lines'] if entry['mask_type']=='binary_paint' else ['explicit_lines']):
            if method=='explicit_lines':
                geo=extract_court_lines(mask,entry['a_side_direction']);named=geo.get('named',{k:None for k in 'ABCD'})
            else:
                geo=extract_paint(mask,method,CONFIG['epsilon'],CONFIG['border_fraction'])
                named=assign_paint_identity(geo,entry['orientation_cue'])['points']
            evaluation=evaluate(named,gt,mask.shape,geo)
            path=f"{entry['mask_type']}/{entry['id']}_{method}.png"
            panel=paint_overlay(rgb,mask,geo,named,gt,entry,evaluation);panel.save(out/path)
            row=dict(id=entry['id'],method=method,mask_type=entry['mask_type'],group=entry['group'],shape=list(mask.shape),
                     geometry=geo,named_points=named,evaluation=evaluation,overlay=path,
                     automatic_named_output={k:None for k in 'ABCD'},automatic_identity_reason='mask geometry alone lacks reviewed orientation/handedness')
            results.append(row)
            if method in ('boundary_lines','explicit_lines'):
                panel.thumbnail((480,580));gallery.append((entry['id'],panel))
            # A deliberately wrong negative control: never used as actual output.
            if method=='polygon' and geo['accepted']:
                raw={k:geo['points'][i] if geo['supported'][i] else None for i,k in enumerate('ABCD')}
                results.append(dict(id=entry['id'],method='arbitrary_order_negative_control',mask_type=entry['mask_type'],group=entry['group'],shape=list(mask.shape),
                          geometry=geo,named_points=raw,evaluation=evaluate(raw,gt,mask.shape,geo),overlay=None))
        print(f"Processed {entry['id']}: {entry['selection_note']}",flush=True)
    summaries=summarize(results)
    dump(out/'results.json',results);dump(out/'summary.json',summaries)
    for page,start in enumerate(range(0,len(gallery),6),1):
        subset=gallery[start:start+6]
        sheet=Image.new('RGB',(480*min(3,len(subset)),580*((len(subset)+2)//3)),'#182331')
        for i,(name,im) in enumerate(subset):sheet.paste(im,((i%3)*480,(i//3)*580))
        sheet.save(out/f'contact_sheet_{page}.jpg',quality=95)
    groups=defaultdict(list)
    for entry in manifest:groups[entry['group']].append(entry['id'])
    duplicates=defaultdict(list)
    for entry in manifest:duplicates[entry['image_pixel_sha256']].append(entry['id'])
    near=[]
    from audit_court_segmentation import phash
    for i,a in enumerate(manifest):
        for b in manifest[i+1:]:
            distance=(phash(payloads[a['id']][0])^phash(payloads[b['id']][0])).bit_count()
            if distance<=4:near.append(dict(first=a['id'],second=b['id'],phash_distance=distance,same_group=a['group']==b['group']))
    dump(out/'grouping.json',dict(groups=dict(groups),same_pixel_duplicates={k:v for k,v in duplicates.items() if len(v)>1},
         near_pairs=near,has_train_test_split=False,prior_training_overlap=True,
         warning='Development diagnostic, not a blind test. All original datasets/splits untouched.'))
    changed=[name for name,want in hashes.items() if sha(ROOT/name)!=want]
    assert not changed,changed
    dump(out/'integrity.json',dict(protected_files=len(hashes),unchanged=True,trained=False))
    dump(out/'protected_inputs.json',hashes)
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
