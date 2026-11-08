"""Read-only segmentation audit. Writes evidence only under outputs/.

No model is loaded or trained. Polygon rasterizations are temporary arrays used
to check saved masks and ground-truth-only corner feasibility, never new labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import itertools
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    'broadcast_v1': 'court segmentation.v1i.coco-segmentation.zip',
    'mixed_v2': 'Basketball_Court_Segmentation.v2i.coco-segmentation.zip',
}
COLORS = {1:(40,210,230),2:(255,70,120),3:(170,100,240),4:(255,210,20)}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def pixel_hash(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def origin_name(name):
    # Preserve the pre-export extension: R_png and R_jpg are different sources.
    return Path(name).name.lower().split('.rf.')[0]


def recording_group(origin):
    if '_frame_' in origin or '_frame' in origin:
        return re.split(r'_frame_?',origin)[0]
    if origin.startswith('video'):
        stem=re.sub(r'(_|\.)(jpg|jpeg|png)$','',origin)
        return re.sub(r'\d+$','',stem)
    if origin.startswith(('camcourt1_','camcourt2_')):
        return 'camcourt_all_cameras__physical_court_unverified'
    if origin.startswith('img_20240102_'):
        return 'img_20240102_photo_session__physical_court_review_required'
    return 'unknown_court__'+origin


def phash(rgb):
    a=cv2.dct(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(32,32)).astype(np.float32))[:8,:8].reshape(-1)[1:]
    bits=a>np.median(a)
    return int(sum(int(b)<<i for i,b in enumerate(bits)))


def polygon_self_crosses(p):
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    n=len(p)
    for i in range(n):
        for j in range(i+2,n):
            if i==0 and j==n-1:continue
            a,b=p[i],p[(i+1)%n];c,d=p[j],p[(j+1)%n]
            if cross(a,b,c)*cross(a,b,d)<-1e-6 and cross(c,d,a)*cross(c,d,b)<-1e-6:
                return True
    return False


def rasterize(annotations,h,w,categories):
    masks={c:np.zeros((h,w),np.uint8) for c in categories}
    issues=[]; polygon_info=[]
    for a in annotations:
        seg=a.get('segmentation')
        if not isinstance(seg,list):
            issues.append(dict(annotation_id=a['id'],issue='unsupported_RLE_or_missing_segmentation'));continue
        if not seg:
            issues.append(dict(annotation_id=a['id'],issue='empty_segmentation'))
        for poly in seg:
            p=np.asarray(poly,dtype=np.float32)
            if p.size<6 or p.size%2 or not np.isfinite(p).all():
                issues.append(dict(annotation_id=a['id'],issue='invalid_polygon_array'));continue
            p=p.reshape(-1,2)
            # COCO polygons may lie on the continuous image edge x=w or y=h.
            out=bool(np.any(p<0) or np.any(p[:,0]>w) or np.any(p[:,1]>h))
            area=float(abs(cv2.contourArea(p)))
            self_cross=polygon_self_crosses(p)
            if out:issues.append(dict(annotation_id=a['id'],issue='polygon_outside_continuous_image_bounds'))
            if area<1:issues.append(dict(annotation_id=a['id'],issue='zero_or_subpixel_polygon'))
            if self_cross:issues.append(dict(annotation_id=a['id'],issue='self_intersecting_polygon'))
            if a['category_id'] not in masks:
                issues.append(dict(annotation_id=a['id'],issue='unknown_category'));continue
            cv2.fillPoly(masks[a['category_id']],[np.round(p).astype(np.int32)],1)
            polygon_info.append(dict(annotation_id=a['id'],category_id=a['category_id'],vertices=len(p),
                                     area=area,outside=out,self_crossing=self_cross))
    return masks,issues,polygon_info


def extract_quad(mask):
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return dict(corners=[],components=0,candidate=False,reason='no paint')
    large=[c for c in contours if cv2.contourArea(c)>=16]
    c=max(contours,key=cv2.contourArea)
    p=cv2.approxPolyDP(c,.02*cv2.arcLength(c,True),True).reshape(-1,2)
    h,w=mask.shape
    edge=bool(np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:,0]) or np.any(mask[:,-1]))
    area=float(cv2.contourArea(c));convex=bool(cv2.isContourConvex(p))
    ok=len(p)==4 and convex and not edge and len(large)==1 and area>=h*w*.001
    return dict(corners=p.tolist(),components=len(large),touches_image_border=edge,
                largest_area=area,convex=convex,candidate=ok,
                reason='four-sided interior candidate, NOT verified ABCD' if ok else 'clipped, multiple, non-quadrilateral or small')


def font(size=16):
    return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)


def panel(rgb,masks,title,subtitle,show_all=True):
    canvas=Image.new('RGB',(1440,540),'#182331')
    paint=rgb.copy();combined=rgb.copy()
    for cid,mask in masks.items():
        sel=mask>0
        if cid==2:paint[sel]=(paint[sel]*.55+np.array(COLORS[2])*.45).astype(np.uint8)
        if show_all:combined[sel]=(combined[sel]*.65+np.array(COLORS.get(cid,(255,255,255)))*.35).astype(np.uint8)
    q=extract_quad(masks.get(2,np.zeros(rgb.shape[:2],np.uint8)))
    if q['corners']:
        p=np.array(q['corners'],np.int32);cv2.polylines(paint,[p],True,(255,255,0),2)
        for i,(x,y) in enumerate(p):cv2.putText(paint,f'P{i+1}',(int(x)+3,int(y)-3),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
    for col,(view,caption) in enumerate([(rgb,'image'),(paint,'paint / approximate polygon, not ABCD'),(combined,'all area labels (overlap retained)')]):
        im=Image.fromarray(view);im.thumbnail((480,450));canvas.paste(im,(col*480+(480-im.width)//2,85))
        d=ImageDraw.Draw(canvas);d.text((col*480+8,60),caption,font=font(14),fill='white')
    d=ImageDraw.Draw(canvas);d.text((10,8),title[:150],font=font(16),fill='white');d.text((10,33),subtitle[:190],font=font(14),fill='#cfdeec')
    return canvas


def main():
    import zipfile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/court_segmentation_audit_20261108')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Audit writes must be under outputs/')
    out.mkdir(parents=True,exist_ok=True)
    # Preserve all inspected data, notebooks and existing segmentation model.
    protected=[]
    for folder in ['data/court_segmentation_external','data/court_segmentation_processed','data/court_mapping','models/court_segmentation']:
        protected.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix.lower() not in ('.mov','.mp4'))
    protected.extend((ROOT/'notebooks').rglob('*.ipynb'))
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in protected}
    dump(out/'protected_inputs.json',hashes)
    records=[];summaries={};lookup={};images_small=[]
    for aid,filename in ARCHIVES.items():
        path=ROOT/'data/court_segmentation_external'/filename
        summary=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),splits={},readmes={},categories={})
        with zipfile.ZipFile(path) as z:
            names=set(z.namelist())
            for n in names:
                if Path(n).name.startswith('README'):summary['readmes'][n]=z.read(n).decode('utf8',errors='replace')
            for split in ['train','valid','test']:
                coco=json.loads(z.read(f'{split}/_annotations.coco.json'))
                cat={a['id']:a['name'] for a in coco['categories']};summary['categories'][split]=cat
                anns=defaultdict(list)
                for a in coco['annotations']:anns[a['image_id']].append(a)
                summary['splits'][split]=dict(images=len(coco['images']),annotations=len(coco['annotations']),annotation_counts=dict(Counter(a['category_id'] for a in coco['annotations'])))
                valid_image_ids={a['id'] for a in coco['images']}
                summary['splits'][split]['dangling_annotation_image_ids']=sorted(set(anns)-valid_image_ids)
                for info in coco['images']:
                    member=f"{split}/{info['file_name']}";key=f"{aid}/{split}/{info['id']}"
                    r=dict(key=key,archive=aid,split=split,image_id=info['id'],file=member,width=info['width'],height=info['height'],
                           origin=origin_name(info['file_name']),issues=[],classes=sorted({a['category_id'] for a in anns[info['id']]}))
                    r['recording_group']=recording_group(r['origin'])
                    if member not in names:r['issues'].append(dict(issue='missing_image'));records.append(r);continue
                    try:rgb=np.array(Image.open(BytesIO(z.read(member))).convert('RGB'))
                    except Exception as e:r['issues'].append(dict(issue='unreadable_image',error=str(e)));records.append(r);continue
                    h,w=rgb.shape[:2]
                    if (h,w)!=(info['height'],info['width']):r['issues'].append(dict(issue='image_metadata_dimensions_mismatch'))
                    masks,issues,polygons=rasterize(anns[info['id']],h,w,cat)
                    r['issues']+=issues;r['polygons']=polygons;r['pixel_sha256']=pixel_hash(rgb);r['phash']=phash(rgb)
                    r['class_pixels']={c:int(m.sum()) for c,m in masks.items()};r['paint_quad']=extract_quad(masks[2])
                    r['overlap_pixels']=int((np.stack(list(masks.values())).sum(axis=0)>1).sum())
                    r['paint_present']=bool(masks[2].any());r['paint_annotations']=sum(a['category_id']==2 for a in anns[info['id']])
                    r['paint_invalid_polygon']=any(p['category_id']==2 and (p['outside'] or p['self_crossing'] or p['area']<1) for p in polygons)
                    if aid=='broadcast_v1':
                        saved=ROOT/'data/court_segmentation_processed'/split/'masks'/f"image_{info['id']:06d}.png"
                        r['processed_mask']=saved.relative_to(ROOT).as_posix()
                        expected=np.stack([masks[c] for c in (3,2,4)],axis=-1)*255
                        if not saved.exists():r['issues'].append(dict(issue='processed_mask_missing'))
                        else:
                            actual=np.array(Image.open(saved));r['processed_shape']=list(actual.shape)
                            r['processed_values']=np.unique(actual).tolist()
                            r['processed_exact_match']=bool(actual.shape==expected.shape and np.array_equal(actual,expected))
                            if actual.shape==expected.shape:
                                r['processed_differing_pixels_per_channel']=[int((actual[:,:,c]!=expected[:,:,c]).sum()) for c in range(3)]
                            if not r['processed_exact_match']:r['issues'].append(dict(issue='processed_mask_differs_from_complete_COCO_rasterization'))
                    lookup[key]=(path,member,info,anns[info['id']],cat)
                    images_small.append((key,cv2.resize(rgb,(160,160))))
                    records.append(r)
                print(f'{aid}/{split}: audited {len(coco["images"])} images',flush=True)
        ar=[r for r in records if r['archive']==aid]
        summary.update(decoded_images=sum('pixel_sha256' in r for r in ar),
            images_with_any_segmentation=sum(bool(r['classes']) for r in ar),
            images_with_paint=sum(r.get('paint_present',False) for r in ar),
            paint_instances=sum(r.get('paint_annotations',0) for r in ar),
            valid_paint_images=sum(r.get('paint_present',False) and not r.get('paint_invalid_polygon',True) for r in ar),
            interior_single_quad_candidates=sum(r.get('paint_quad',{}).get('candidate',False) and not r.get('paint_invalid_polygon',True) for r in ar),
            image_counts_per_class={str(c):sum(c in r['classes'] for r in ar) for c in cat})
        issue_counts=Counter()
        for r in ar:issue_counts.update({i['issue'] for i in r['issues']})
        summary['issue_image_counts']=dict(issue_counts)
        group_stats={}
        for field in ['origin','recording_group','pixel_sha256']:
            groups=defaultdict(list)
            for r in ar:
                if field in r:groups[r[field]].append(r)
            crossing={k:[x['key'] for x in v] for k,v in groups.items() if len({x['split'] for x in v})>1}
            group_stats[field]=dict(groups=len(groups),duplicate_groups=sum(len(v)>1 for v in groups.values()),cross_split_groups=len(crossing),cross_split_members=crossing)
        summary['group_statistics']=group_stats
        summary['paint_quad_corner_counts']=dict(Counter(str(len(r['paint_quad']['corners'])) for r in ar if r.get('paint_present')))
        summaries[aid]=summary
    # Full evidence inventory; machine checks do not certify visual labels.
    dump(out/'images.json',records);dump(out/'archives.json',summaries)
    expected_paths={r['processed_mask'] for r in records if 'processed_mask' in r}
    extras=[]
    for p in (ROOT/'data/court_segmentation_processed').rglob('*.png'):
        if p.relative_to(ROOT).as_posix() in expected_paths:continue
        a=np.array(Image.open(p));split=p.parents[1].name
        matches=[r for r in records if r['archive']=='broadcast_v1' and r['split']==split and Path(r['file']).stem.startswith(p.stem)]
        extras.append(dict(path=p.relative_to(ROOT).as_posix(),shape=list(a.shape),values=np.unique(a).tolist(),possible_source_keys=[r['key'] for r in matches],
                           equal_to_current_mask=[r['key'] for r in matches if np.array_equal(a,np.array(Image.open(ROOT/r['processed_mask'])))]))
    dump(out/'unindexed_processed_masks.json',extras)
    # Near-duplicate candidates, not automatic duplicate verdicts.
    hashes64=np.array([r['phash'] for r in records],np.uint64);near=[]
    for i,r in enumerate(records):
        distances=np.bitwise_count(hashes64[i+1:]^hashes64[i])
        for off in np.where(distances<=4)[0]:
            j=i+1+int(off);s=records[j]
            if r['split']==s['split'] and r['archive']==s['archive']:continue
            if r['origin']==s['origin'] and r['archive']==s['archive']:continue
            near.append(dict(first=r['key'],second=s['key'],distance=int(distances[off]),same_inferred_group=r['recording_group']==s['recording_group']))
    near.sort(key=lambda r:(r['distance'],r['first'],r['second']))
    dump(out/'near_duplicate_candidates.json',near)
    exact=defaultdict(list)
    for r in records:exact[r['pixel_sha256']].append(r['key'])
    dump(out/'exact_pixel_duplicates.json',{k:v for k,v in exact.items() if len(v)>1})
    # Reuse matched original images with reviewed keypoints solely for an oracle diagnostic.
    release=ROOT/'data/court_landmark_training/expanded75_20261108'
    split_by_id={}
    for p in (release/'splits').glob('*.json'):
        data=json.loads(p.read_text(encoding='utf8'))
        items=data if isinstance(data,list) else data.get('images',data.get('records',[]))
        for x in items:split_by_id[x if isinstance(x,str) else x['image_id']]=p.stem
    oracle=[];release_overlaps=[]
    manifest=json.loads((release/'manifest.json').read_text(encoding='utf8'))['images']
    for entry in manifest:
        rgb=np.array(Image.open(release/entry['file']).convert('RGB'));ph=pixel_hash(rgb)
        matches=exact.get(ph,[])
        if not matches:continue
        release_overlaps.append(dict(image_id=entry['image_id'],keypoint_split=split_by_id.get(entry['image_id']),court_group=entry['court_group'],segmentation_matches=matches))
        label=json.loads((release/'labels'/f"{entry['image_id']}.json").read_text(encoding='utf8'))
        if label['review_status']!='reviewed' or not all(k['state']=='visible' for k in label['landmarks']):continue
        target=np.array([next(k['xy'] for k in label['landmarks'] if k['id']==n) for n in 'ABCD'])
        r=next(r for r in records if r['key']==matches[0]);q=r['paint_quad']
        result=dict(image_id=entry['image_id'],key=matches[0],quad=q,ground_truth_abcd=target.tolist(),
                    caveat='Ground-truth mask; GT-assisted unordered assignment measures geometric agreement only, NOT automatic ABCD identity or model accuracy.')
        if len(q['corners'])==4:
            pts=np.array(q['corners'],float)
            best=min(itertools.permutations(range(4)),key=lambda ix:np.linalg.norm(pts[list(ix)]-target,axis=1).mean())
            errors=np.linalg.norm(pts[list(best)]-target,axis=1)
            result.update(oracle_best_permutation=list(best),errors_pixels=errors.tolist(),mean_pixel_error=float(errors.mean()),
                          normalized_mean_error=float(errors.mean()/np.hypot(entry['width'],entry['height'])),
                          pck5=float((errors/np.hypot(entry['width'],entry['height'])<=.05).mean()))
        oracle.append(result)
    dump(out/'keypoint_release_overlap.json',release_overlaps);dump(out/'ground_truth_mask_corner_oracle.json',oracle)
    # Deterministic review coverage: typical, missing paint, clipped, issues, multiple components.
    def load(key):
        path,member,info,anns,cat=lookup[key]
        with zipfile.ZipFile(path) as z:rgb=np.array(Image.open(BytesIO(z.read(member))).convert('RGB'))
        masks,_,_=rasterize(anns,*rgb.shape[:2],cat)
        return rgb,masks
    review=[]
    for aid in ARCHIVES:
        ar=[r for r in records if r['archive']==aid];chosen=[]
        pools=[('typical_'+split,[r for r in ar if r['split']==split and r.get('paint_quad',{}).get('candidate')]) for split in ['train','valid','test']]
        pools += [('missing_paint',[r for r in ar if not r['paint_present']]),
                  ('clipped',[r for r in ar if r['paint_present'] and r['paint_quad'].get('touches_image_border')]),
                  ('multiple_components',[r for r in ar if r['paint_quad']['components']>1]),
                  ('non_quad',[r for r in ar if r['paint_present'] and len(r['paint_quad']['corners'])!=4]),
                  ('source_issue',[r for r in ar if any(i['issue']!='processed_mask_differs_from_complete_COCO_rasterization' for i in r['issues'])]),
                  ('processed_mismatch',[r for r in ar if r.get('processed_exact_match') is False])]
        for reason,pool in pools:
            if pool:
                r=next((r for r in pool if r['key'] not in [x[1]['key'] for x in chosen]),pool[0]);chosen.append((reason,r))
        sheets=[]
        for reason,r in chosen:
            rgb,masks=load(r['key'])
            sheets.append(panel(rgb,masks,f"{r['key']} | {reason} | {Path(r['file']).name[:90]}",
                                f"Paint components: {r['paint_quad']['components']}; approximate vertices: {len(r['paint_quad']['corners'])}; classes: {r['classes']}"))
            review.append(dict(key=r['key'],reason=reason,file=r['file']))
        for page,start in enumerate(range(0,len(sheets),3),1):
            subset=sheets[start:start+3];sheet=Image.new('RGB',(1440,540*len(subset)),'#182331')
            for i,p in enumerate(subset):sheet.paste(p,(0,i*540))
            sheet.save(out/f'{aid}_review_{page}.jpg',quality=94)
    dump(out/'visual_review_manifest.json',review)
    # Nearest cross-split examples for visual verification (limit repeated origins).
    sheet=Image.new('RGB',(960,340*8),'#182331');selected=[];used=set()
    small=dict(images_small)
    for n in near:
        pair=(next(r['origin'] for r in records if r['key']==n['first']),next(r['origin'] for r in records if r['key']==n['second']))
        if pair in used:continue
        used.add(pair);selected.append(n)
        if len(selected)==8:break
    for i,n in enumerate(selected):
        for col,key in enumerate([n['first'],n['second']]):
            rgb,_=load(key);im=Image.fromarray(rgb);im.thumbnail((480,290));sheet.paste(im,(col*480,340*i+45))
            ImageDraw.Draw(sheet).text((col*480+8,340*i+6),f'{key} | phash distance {n["distance"]}',font=font(15),fill='white')
    sheet.save(out/'cross_split_near_duplicates.jpg',quality=94);dump(out/'shown_near_duplicates.json',selected)
    changed=[name for name,digest in hashes.items() if sha(ROOT/name)!=digest]
    assert not changed,changed
    dump(out/'integrity.json',dict(protected_files=len(hashes),unchanged=True,trained=False,modified_source_labels=False))
    print(json.dumps({aid:{k:v for k,v in s.items() if k in ['decoded_images','images_with_paint','paint_instances','valid_paint_images','interior_single_quad_candidates','issue_image_counts','paint_quad_corner_counts']} for aid,s in summaries.items()},indent=2))
    print(f'Unindexed masks: {len(extras)}; near pairs: {len(near)}; release overlap images: {len(release_overlaps)}; oracle examples: {len(oracle)}',flush=True)


if __name__=='__main__':
    main()
