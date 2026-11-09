"""Frozen Court A checkpoint sensitivity; masks/artifacts live only in outputs.

Prepare image-seeded GrabCut masks, inspect their overlay, then run inference.
No optimizer, training, annotation edits, or automatic human-verification claims.
"""
from pathlib import Path
from itertools import permutations
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from courtvision.court_registration_v2.core import ROOT, read_json, write_json, read_image, digest
from courtvision.court_registration_v2.learning import ROLES, decode, image_metrics
from courtvision.court_registration_v2.memorization import checkpoint_metadata
from courtvision.landmark_transfer import ResNet18Heatmaps, imagenet_normalize, state_fingerprint
from courtvision.landmark_cnn import letterbox, image_tensor, to_canvas

RUNS = {
    'ON': ROOT/'outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic',
    'OFF': ROOT/'outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation',
}
POLYGONS = [
    [[907,505],[921,495],[939,492],[949,502],[949,516],[942,525],[946,537],
     [962,543],[974,558],[981,592],[987,645],[982,654],[970,653],[965,641],
     [962,613],[959,644],[960,658],[956,673],[962,685],[978,699],[997,724],
     [1007,733],[1017,735],[1020,743],[1007,752],[995,758],[979,765],
     [974,758],[987,747],[975,731],[953,713],[938,697],[931,729],[926,755],
     [928,761],[920,771],[887,776],[881,770],[887,762],[903,754],[912,750],
     [914,729],[914,711],[918,686],[917,678],[917,663],[916,641],[916,607],
     [906,616],[894,626],[884,635],[874,632],[876,623],[890,610],[904,590],
     [916,577],[918,555],[921,542],[912,535],[910,528],[905,525],[908,517]],
    [[1091,509],[1106,505],[1117,510],[1117,519],[1110,527],[1109,536],
     [1124,539],[1131,536],[1130,523],[1132,514],[1140,505],[1146,511],
     [1144,526],[1146,543],[1138,552],[1122,553],[1116,560],[1111,579],
     [1107,590],[1115,615],[1114,631],[1107,648],[1103,663],[1104,674],[1119,677],
     [1127,680],[1124,688],[1105,691],[1095,686],[1094,676],[1094,662],
     [1098,640],[1094,632],[1083,630],[1073,643],[1060,668],[1062,677],
     [1066,689],[1059,695],[1052,689],[1047,680],[1048,666],[1056,653],
     [1068,631],[1073,615],[1079,591],[1082,575],[1088,561],[1087,552],
     [1092,539],[1100,533],[1091,531],[1085,527],[1084,518]],
]
# Fixed candidates chosen for spatial coverage, before model inference. Rejected
# placements are recorded; no placement is selected according to model errors.
CONTROL_SHIFTS = [(-700,0), (-400,-140), (350,-180), (-750,250),
                  (-330,260), (200,250), (600,-180)]
GUARD_RADIUS = 40


def translate_mask(mask, dx, dy):
    ys, xs = np.nonzero(mask)
    if not len(xs) or (xs+dx).min() < 0 or (ys+dy).min() < 0 or (xs+dx).max() >= mask.shape[1] or (ys+dy).max() >= mask.shape[0]:
        raise ValueError('Mask would be clipped')
    out = np.zeros_like(mask)
    out[ys+dy, xs+dx] = True
    return out


def validate_mask(mask, player_mask, guard, *, control=False):
    if mask.dtype != bool or mask.shape != player_mask.shape or mask.shape != guard.shape:
        raise ValueError('Mask shape/type mismatch')
    if np.any(mask & guard):
        raise ValueError('Mask overlaps a protected corner neighborhood')
    if int(mask.sum()) != int(player_mask.sum()):
        raise ValueError('Control area differs from player area')
    if control and np.any(mask & cv2.dilate(player_mask.astype(np.uint8), np.ones((21,21),np.uint8)).astype(bool)):
        raise ValueError('Control overlaps a player or safety buffer')


def apply_fill(image, mask, fill):
    result = image.copy()
    result[mask] = np.asarray(fill, dtype=np.uint8)
    if not np.array_equal(result[~mask], image[~mask]):
        raise ValueError('Unmasked pixels changed')
    return result


def inputs(out):
    row = read_json(out/'holdout_input.json')
    if row['image_id'] != 'phase3a_random_f000666' or row['court_group'] != 'local_court_recordings_unverified':
        raise ValueError('Only the specified Court A diagnostic image is permitted')
    for key in ('image', 'annotation'):
        if digest(row[key+'_path']) != row[key+'_sha256']:
            raise ValueError('Frozen diagnostic input changed')
    im = read_image(row['image_path'])
    if im.shape != (1080,1920,3): raise ValueError('Unexpected native resolution')
    guard = np.zeros(im.shape[:2], np.uint8)
    for x, y in row['targets']['xy']:
        cv2.circle(guard, (round(x),round(y)), GUARD_RADIUS, 1, -1)
    return row, im, guard.astype(bool)


def prepare(out):
    row, im, guard = inputs(out)
    folder = out/'masks'
    folder.mkdir(exist_ok=False)
    ball = np.zeros(im.shape[:2], np.uint8)
    cv2.circle(ball, (1131,504), 16, 1, -1)
    player = np.zeros(im.shape[:2], bool)
    components = []
    for i, poly in enumerate(POLYGONS):
        seed = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(seed, [np.asarray(poly,np.int32)], 1)
        probable = cv2.dilate(seed, np.ones((15,15),np.uint8))
        sure = cv2.erode(seed, np.ones((9,9),np.uint8))
        trimap = np.full(seed.shape, cv2.GC_BGD, np.uint8)
        trimap[probable.astype(bool)] = cv2.GC_PR_BGD
        trimap[seed.astype(bool)] = cv2.GC_PR_FGD
        trimap[sure.astype(bool)] = cv2.GC_FGD
        trimap[ball.astype(bool)] = cv2.GC_BGD
        cv2.setRNGSeed(42+i)
        cv2.grabCut(im, trimap, None, np.zeros((1,65)), np.zeros((1,65)), 3, cv2.GC_INIT_WITH_MASK)
        mask = np.isin(trimap, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
        # Prevent thin basket-support bars from leaking into the silhouette.
        # This image-based refinement is fixed before any checkpoint inference.
        mask &= cv2.dilate(seed, np.ones((3,3),np.uint8))
        mask = cv2.dilate(mask, np.ones((5,5),np.uint8)).astype(bool)
        mask &= ~ball.astype(bool)
        if np.any(mask & guard): raise ValueError('Player mask intersects corner guard')
        player |= mask
        components.append(dict(player=i, pixels=int(mask.sum()), seed_polygon=poly))
        cv2.imwrite(str(folder/f'person_{i}.png'), mask.astype(np.uint8)*255)
    validate_mask(player, player, guard)
    cv2.imwrite(str(folder/'players.png'), player.astype(np.uint8)*255)
    cv2.imwrite(str(folder/'corner_guards.png'), guard.astype(np.uint8)*255)
    conditions = [dict(name='original', mask=None, type='original'),
                  dict(name='players', mask='masks/players.png', type='players')]
    rejected = []
    for dx,dy in CONTROL_SHIFTS:
        try:
            mask = translate_mask(player,dx,dy)
            validate_mask(mask,player,guard,control=True)
            if np.any(mask & ball.astype(bool)): raise ValueError('Control overlaps retained basketball')
        except ValueError as exc:
            rejected.append(dict(shift=[dx,dy],reason=str(exc))); continue
        name = 'control_'+str(sum(c['type']=='background_control' for c in conditions)+1)
        cv2.imwrite(str(folder/(name+'.png')),mask.astype(np.uint8)*255)
        conditions.append(dict(name=name,mask='masks/'+name+'.png',type='background_control',shift=[dx,dy]))
    if len(conditions) < 6: raise ValueError('Need at least four valid independent control placements')
    fill = np.median(im.reshape(-1,3),axis=0).round().astype(int).tolist()
    # Mask-review image: local tint on original pixels, no prediction overlays.
    overlay = im.copy()
    overlay[player] = (overlay[player]*.45+np.array([30,30,255])*.55).astype(np.uint8)
    contours,_ = cv2.findContours(player.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contours,-1,(0,255,0),1)
    for i,(x,y) in enumerate(row['targets']['xy']):
        cv2.circle(overlay,(round(x),round(y)),GUARD_RADIUS,(0,255,255),2)
        cv2.putText(overlay,'GT'+str(i),(round(x)+5,round(y)-10),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    cv2.circle(overlay,(1131,504),16,(255,255,0),2)
    cv2.imwrite(str(out/'mask_review_native.png'),overlay)
    cv2.imwrite(str(out/'mask_review_detail.png'),cv2.resize(overlay[460:810,840:1180],(1020,1050),interpolation=cv2.INTER_NEAREST))
    previews = []
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    for condition in conditions:
        if condition['mask']:
            mask = cv2.imread(str(out/condition['mask']),0)>0
            altered = apply_fill(im,mask,fill)
        else: altered = im
        tile=Image.new('RGB',(768,490),'#14232c')
        tile.paste(Image.fromarray(cv2.cvtColor(altered,cv2.COLOR_BGR2RGB)).resize((768,432)),(0,58))
        ImageDraw.Draw(tile).text((10,10),condition['name']+' | '+condition['type'],font=font,fill='white')
        previews.append(tile)
    sheet=Image.new('RGB',(1536,((len(previews)+1)//2)*490),'#14232c')
    for i,t in enumerate(previews):sheet.paste(t,((i%2)*768,(i//2)*490))
    sheet.save(out/'conditions_before_inference.jpg',quality=95)
    plan=dict(image_id=row['image_id'], image_sha256=row['image_sha256'], method='OpenCV GrabCut, visually drawn silhouette seeds, 3 iterations, polygon-constrained foreground, 2px boundary dilation',
        mask_is_training_ground_truth=False, human_verified=False, components=components,
        retained_basketball=dict(center=[1131,504],radius=16),corner_guard_radius_px=GUARD_RADIUS,
        fill_strategy='One constant per-channel median of the original image; same BGR value for every masked condition',
        fill_bgr=fill, player_mask_area_pixels=int(player.sum()),fraction_of_image=float(player.mean()),
        conditions=conditions,rejected_control_candidates=rejected,
        visual_review=dict(status='pending',reviewer=None),
        scope='Predefined exploratory intervention; no predictions used to choose masks or controls',
        mask_hashes={str(p.relative_to(out)):digest(p) for p in folder.glob('*.png')})
    write_json(out/'mask_plan.json',plan)
    print('MASKS PREPARED: visually review mask_review_detail.png and conditions_before_inference.jpg before inference')


@torch.inference_mode()
def run(out):
    row, im, guard = inputs(out)
    plan=read_json(out/'mask_plan.json')
    if plan['visual_review']['status']!='accepted_for_exploratory_diagnostic':
        raise ValueError('Mask visual review is pending')
    for name,h in plan['mask_hashes'].items():
        if digest(out/name)!=h:raise ValueError('Reviewed mask changed')
    destination=out/'inference'; destination.mkdir(exist_ok=False)
    (destination/'images').mkdir();(destination/'overlays').mkdir()
    frozen_plan=digest(out/'mask_plan.json')
    player=cv2.imread(str(out/'masks/players.png'),0)>0
    images={};masks={}
    for c in plan['conditions']:
        mask=np.zeros(im.shape[:2],bool) if c['mask'] is None else cv2.imread(str(out/c['mask']),0)>0
        if c['mask']:validate_mask(mask,player,guard,control=c['type']=='background_control')
        altered=apply_fill(im,mask,plan['fill_bgr'])
        if not np.array_equal(altered[guard],im[guard]):raise ValueError('Corner pixels changed')
        images[c['name']]=altered;masks[c['name']]=mask
        cv2.imwrite(str(destination/'images'/f'{c["name"]}.png'),altered)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    results=[];probabilities={};weight_checks={};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    for mode,folder in RUNS.items():
        checkpoint=folder/'best_diagnostic.pt';sha=digest(checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=ResNet18Heatmaps(16,initialize_pretrained=False).eval();model.load_state_dict(saved['model_state'])
        model.requires_grad_(False);fingerprint=state_fingerprint(model)
        cfg=saved['config']
        if cfg['input_size']!=384 or cfg['model_ids']!=list(ROLES):raise ValueError('Unexpected checkpoint schema')
        baseline=None
        for c in plan['conditions']:
            image=images[c['name']];canvas,tr=letterbox(image,384)
            logits,vis=model(imagenet_normalize(image_tensor(canvas))[None])
            pred,peak=decode(logits[0],tr)
            if baseline is None:
                baseline=pred.copy()
                previous=read_json(folder/'result.json')['diagnostic_holdout']['selected']['images'][0]
                if not np.array_equal(pred,np.asarray(previous['predictions'])) or not np.array_equal(peak,np.asarray(previous['peak_scores'],np.float32)):
                    raise ValueError('Original-image predictions differ from the saved diagnostic')
            m=image_metrics(pred,row)
            e=list(m['errors'].values());movement=np.linalg.norm(pred-baseline,axis=1)
            mask=masks[c['name']];ys,xs=np.nonzero(mask)
            boundary=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
            distance=cv2.distanceTransform((~boundary).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if mask.any() else None
            raw_indices=logits[0].flatten(1).argmax(-1).numpy()
            m.update(model=mode,condition=c['name'],condition_type=c['type'],predictions=pred.tolist(),
                heatmap_peak_xy=np.c_[raw_indices%192,raw_indices//192].tolist(),peak_scores=peak.tolist(),
                mean_pixel_error=float(np.mean([v['pixel_error'] for v in e])),nme=float(np.mean([v['nme'] for v in e])),
                pck1=sum(v['pck1'] for v in e)/4,pck5=sum(v['pck5'] for v in e)/4,
                peak_movement_pixels=movement.tolist(),mean_peak_movement_pixels=float(movement.mean()),
                mask_area_pixels=int(mask.sum()),mask_boundary_distance_px=[],peaks_inside_mask=[],
                visibility_scores=vis[0].sigmoid().tolist(),scores_calibrated=False,optimizer_steps=0)
            for x,y in pred:
                inside=0<=x<image.shape[1] and 0<=y<image.shape[0]
                ix,iy=int(round(x)),int(round(y));ix=min(1919,max(0,ix));iy=min(1079,max(0,iy))
                m['mask_boundary_distance_px'].append(float(distance[iy,ix]) if inside and distance is not None else None)
                m['peaks_inside_mask'].append(bool(mask[iy,ix]) if inside else False)
            gt=np.asarray(row['targets']['xy']);dist=np.linalg.norm(pred[:,None]-gt[None,:],axis=-1)
            assignment=min(permutations(range(4)),key=lambda p:sum(dist[i,p[i]] for i in range(4)))
            m['diagnostic_best_assignment']=list(assignment)
            m['semantic_assignment_identity']=assignment==(0,1,2,3)
            results.append(checkpoint_metadata(m))
            probabilities[mode+'_'+c['name']]=logits[0].flatten(1).softmax(-1).reshape(4,192,192).numpy()
            rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            overlay=Image.new('RGB',(1920,1230),'#14232c');overlay.paste(rgb,(0,90));d=ImageDraw.Draw(overlay)
            d.text((15,8),f'Augmentation {mode} | {c["name"]} | Mean error {m["mean_pixel_error"]:.2f} px | PCK5 {100*m["pck5"]:.0f}%',font=font,fill='white')
            d.text((15,48),'Green=GT; orange=prediction. 0/1=baseline sides 0/1; 2/3=free-throw sides 0/1.',font=font,fill='white')
            for j,((gx,gy),(px,py)) in enumerate(zip(gt,pred)):
                gy+=90;py+=90
                d.ellipse((gx-8,gy-8,gx+8,gy+8),outline='#55ff70',width=3)
                d.text((gx+10,gy+12),'GT'+str(j),font=font,fill='#55ff70',stroke_width=1,stroke_fill='black')
                if 0<=px<1920 and 90<=py<1170:
                    d.line((px-10,py-10,px+10,py+10),fill='#ffac40',width=3);d.line((px-10,py+10,px+10,py-10),fill='#ffac40',width=3)
                    d.text((px+12,py-32),'P'+str(j),font=font,fill='#ffac40',stroke_width=1,stroke_fill='black')
            d.text((15,1180),'Exploratory previously inspected holdout; no training. Mask artifacts are possible.',font=font,fill='white')
            overlay.save(destination/'overlays'/f'{mode}_{c["name"]}.png')
        weight_checks[mode]=dict(checkpoint_sha256=sha,checkpoint_unchanged=digest(checkpoint)==sha,
                                state_unchanged=state_fingerprint(model)==fingerprint,original_predictions_reproduced=True)
    np.savez_compressed(destination/'heatmaps.npz',**probabilities)
    write_json(destination/'metrics.json',results)
    write_json(destination/'execution_checks.json',dict(weights=weight_checks,optimizer_steps=0,
        source_image_unchanged=digest(row['image_path'])==row['image_sha256'],
        annotation_unchanged=digest(row['annotation_path'])==row['annotation_sha256'],
        mask_plan_unchanged=digest(out/'mask_plan.json')==frozen_plan,corner_guard_pixels_preserved=True,
        fill_bgr=plan['fill_bgr'],native_dimensions=[1920,1080],input_size=384,heatmap_size=192))
    for mode in RUNS:
        sheet=Image.new('RGB',(3*960,((len(plan['conditions'])+2)//3)*615),'#14232c')
        for i,c in enumerate(plan['conditions']):
            tile=Image.open(destination/'overlays'/f'{mode}_{c["name"]}.png').resize((960,615))
            sheet.paste(tile,((i%3)*960,(i//3)*615))
        sheet.save(destination/f'{mode}_all_conditions.jpg',quality=95)
        fig,axes=plt.subplots(len(plan['conditions']),4,figsize=(13,3*len(plan['conditions'])),squeeze=False)
        _,tr=letterbox(im,384);gt=(to_canvas(row['targets']['xy'],tr)+.5)/2-.5
        for i,c in enumerate(plan['conditions']):
            prob=probabilities[mode+'_'+c['name']]
            for j in range(4):
                p=prob[j];ax=axes[i,j];ax.imshow(np.log10(np.maximum(p/p.max(),1e-5)),cmap='magma',vmin=-5,vmax=0)
                ax.scatter(*gt[j],facecolors='none',edgecolors='lime',s=45);y,x=np.unravel_index(p.argmax(),p.shape);ax.scatter(x,y,c='cyan',marker='x')
                ax.set_title(c['name']+' '+str(j),fontsize=8)
        fig.suptitle(mode+' frozen checkpoint: per-condition heatmaps (relative intensity)');fig.tight_layout()
        fig.savefig(destination/f'{mode}_heatmaps.png',dpi=130);plt.close(fig)
    print('INFERENCE COMPLETE:',len(results),'model/condition evaluations; zero optimizer steps')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--output',required=True)
    args=parser.parse_args();out=(ROOT/args.output).resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Diagnostics must remain under outputs')
    (prepare if args.action=='prepare' else run)(out)
