"""Fixed Top-5 peak diagnostic on the original Court A recording holdout.

NMS has no access to ground truth. Ground truth scores candidates and describes
activation only; it never selects deployable correspondences or model weights.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from courtvision.court_registration_v2.core import ROOT,read_json,write_json,read_image,digest
from courtvision.court_registration_v2.learning import V2Dataset,ROLES,decode
from courtvision.court_registration_v2.memorization import checkpoint_metadata
from courtvision.landmark_cnn import to_canvas,from_canvas
from courtvision.landmark_transfer import ResNet18Heatmaps,state_fingerprint

RUNS={
    'ON':ROOT/'outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic',
    'OFF':ROOT/'outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation',
}


def separated_local_peaks(probability,radius=6):
    """Return all positive local modes before/after fixed Euclidean NMS.

    A connected flat maximum is one candidate, with deterministic row/column
    tie-breaking. Do not manufacture five peaks from a flat map or broad mode.
    Padding is deliberately not excluded from scoring or selection.
    """
    p=np.asarray(probability,np.float32)
    if p.ndim!=2 or not np.isfinite(p).all() or (p<0).any() or radius<1:
        raise ValueError('Expected a finite nonnegative 2D map and positive radius')
    local=(p==cv2.dilate(p,np.ones((3,3),np.uint8))) & (p>0)
    count,labels=cv2.connectedComponents(local.astype(np.uint8),connectivity=8)
    raw=[]
    for label in range(1,count):
        indices=np.flatnonzero(labels.ravel()==label)
        values=p.ravel()[indices];index=int(indices[np.argmax(values)])
        y,x=divmod(index,p.shape[1])
        raw.append(dict(heatmap_xy=[x,y],score=float(p[y,x]),plateau_pixels=len(indices)))
    raw.sort(key=lambda r:(-r['score'],r['heatmap_xy'][1],r['heatmap_xy'][0]))
    selected=[]
    for i,peak in enumerate(raw):
        peak['raw_local_rank']=i+1
        xy=np.asarray(peak['heatmap_xy'])
        if all(np.sum((xy-np.asarray(q['heatmap_xy']))**2)>radius**2 for q in selected):
            selected.append(dict(peak,rank=len(selected)+1))
    return selected,raw


def heatmap_to_native(xy,transform,shape):
    h,w=shape
    return from_canvas((np.asarray(xy,np.float64)+.5)*[transform['size']/w,transform['size']/h]-.5,transform)


def bilinear(p,xy):
    x,y=xy;x0,y0=int(np.floor(x)),int(np.floor(y));fx,fy=x-x0,y-y0
    if not (0<=x0<p.shape[1]-1 and 0<=y0<p.shape[0]-1):return None
    return float((1-fx)*(1-fy)*p[y0,x0]+fx*(1-fy)*p[y0,x0+1]+(1-fx)*fy*p[y0+1,x0]+fx*fy*p[y0+1,x0+1])


def decorate(peaks,transform,shape,gt,diagonal):
    result=[]
    for peak in peaks:
        native=heatmap_to_native(peak['heatmap_xy'],transform,shape)
        distance=float(np.linalg.norm(native-gt))
        result.append(dict(peak,native_xy=native.tolist(),pixel_error=distance,nme=distance/diagonal,
            pck1=distance<=.01*diagonal,pck5=distance<=.05*diagonal,
            in_original_image=bool(0<=native[0]<transform['width'] and 0<=native[1]<transform['height'])))
    return result


def neighborhood(p,gt_native,gt_heatmap,native_grid,content,raw_peaks,nms_peaks,diagonal):
    distance=np.linalg.norm(native_grid-gt_native,axis=-1)
    stats={}
    for threshold in (.01,.05):
        mask=(distance<=threshold*diagonal)&content
        indices=np.flatnonzero(mask.ravel());values=p.ravel()[indices]
        index=int(indices[np.argmax(values)]);y,x=divmod(index,p.shape[1])
        raw_inside=[q for q in raw_peaks if q['pixel_error']<=threshold*diagonal]
        kept_inside=[q for q in nms_peaks if q['pixel_error']<=threshold*diagonal]
        stats[str(threshold)]=dict(radius_native_px=threshold*diagonal,cells=int(mask.sum()),
            maximum_probability=float(p[y,x]),maximum_relative_to_global_peak=float(p[y,x]/p.max()),
            max_xy_heatmap=[x,y],max_xy_native=native_grid[y,x].tolist(),
            probability_mass=float(p[mask].sum()),
            density_relative_to_uniform_content=float(p[mask].mean()/p[content].mean()),
            raw_local_maxima_count=len(raw_inside),separated_local_maxima_count=len(kept_inside),
            strongest_raw_local_rank=raw_inside[0]['raw_local_rank'] if raw_inside else None,
            strongest_separated_local_rank=kept_inside[0]['rank'] if kept_inside else None)
    exact=bilinear(p,gt_heatmap)
    return dict(at_gt_bilinear_probability=exact,
                at_gt_relative_to_global_peak=exact/float(p.max()) if exact is not None else None,
                neighborhoods=stats)


def coordinate_checks(transform,gt):
    canvas=to_canvas(gt,transform);restored=from_canvas(canvas,transform)
    heat=(canvas+.5)/2-.5
    # Independent algebra for THIS 1920x1080 -> 384x216 + top84 pipeline.
    independent=np.c_[heat[:,0]*10+4.5,heat[:,1]*10-415.5]
    maximum=float(np.max(np.abs(independent-gt)))
    if maximum>.001 or np.max(np.abs(restored-gt))>.001:raise ValueError('Coordinate roundtrip mismatch')
    synthetic=torch.full((4,192,192),-100.)
    nearest=np.rint(heat).astype(int)
    for i,(x,y) in enumerate(nearest):synthetic[i,y,x]=0
    decoded,_=decode(synthetic,transform)
    errors=np.linalg.norm(decoded-gt,axis=1)
    if np.max(errors)>np.sqrt(2)*5+.001:raise ValueError('Synthetic decoding exceeds quantization bound')
    return dict(transform=transform,gt_native=gt.tolist(),gt_heatmap=heat.tolist(),
        native_from_heatmap_formula='x=10*u+4.5; y=10*v-415.5',
        independent_formula_max_error_px=maximum,roundtrip_max_error_px=float(np.max(np.abs(restored-gt))),
        synthetic_target_peak_error_px=errors.tolist(),synthetic_all_four_pck1=bool((errors<.01*np.hypot(1920,1080)).all()),
        native_step_per_heatmap_cell_px=10,half_cell_quantization_bound_px=float(np.sqrt(2)*5))


def visuals(folder,source,rows,probabilities,transform):
    native=folder/'overlays';native.mkdir()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    colors=['#ff9f43','#ffe66b','#48dbe7','#f58cff','#a7b6ff']
    tiles=[]
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    zoom,zaxes=plt.subplots(2,4,figsize=(16,8))
    for i,row in enumerate(rows):
        image=Image.fromarray(cv2.cvtColor(source,cv2.COLOR_BGR2RGB))
        panel=Image.new('RGB',(1920,1240),'#14232c');panel.paste(image,(0,110));draw=ImageDraw.Draw(panel)
        draw.text((15,10),row['model']+' | '+row['role']+' | rank1 = existing argmax',font=font,fill='white')
        draw.text((15,55),'Green=ground truth; numbered crosses=Top-5 score ranks. Scores are uncalibrated.',font=font,fill='white')
        gx,gy=row['gt_native'];gy+=110
        draw.ellipse((gx-11,gy-11,gx+11,gy+11),outline='#49ff75',width=4)
        draw.text((gx+13,gy+13),'GT',font=font,fill='#49ff75',stroke_width=2,stroke_fill='black')
        for peak,color in zip(row['top5'],colors):
            if not peak['in_original_image']:continue
            x,y=peak['native_xy'];y+=110
            draw.line((x-11,y-11,x+11,y+11),fill=color,width=4);draw.line((x-11,y+11,x+11,y-11),fill=color,width=4)
            draw.text((min(1640,max(12,x+12)),y-32),f'#{peak["rank"]} p={peak["score"]:.4g}',font=font,fill=color,stroke_width=1,stroke_fill='black')
        closest=row['nearest_top5']
        draw.text((15,1200),f'Nearest Top-5: rank {closest["rank"]}, {closest["pixel_error"]:.2f}px | PCK1={row["top5_pck1"]}, PCK5={row["top5_pck5"]}',font=font,fill='white')
        panel.save(native/(row['model']+'_'+str(row['channel'])+'.png'))
        tile=panel.copy();tile.thumbnail((640,420));tiles.append(tile)
        p=probabilities[row['model']][row['channel']];rel=p/p.max()
        hx,hy=row['gt_heatmap'];radius1=.01*np.hypot(1920,1080)/10;radius5=radius1*5
        for ax in (axes[i//4,i%4],zaxes[i//4,i%4]):
            artist=ax.imshow(np.log10(np.maximum(rel,1e-6)),vmin=-6,vmax=0,cmap='magma')
            ax.scatter(hx,hy,s=65,marker='o',facecolors='none',edgecolors='lime',linewidths=1.5)
            ax.add_patch(Circle((hx,hy),radius1,fill=False,edgecolor='lime',linewidth=.8))
            ax.add_patch(Circle((hx,hy),radius5,fill=False,edgecolor='lime',linestyle='--',linewidth=.8))
            for peak,color in zip(row['top5'],colors):
                x,y=peak['heatmap_xy'];ax.scatter(x,y,c=color,s=40,marker='x');ax.text(x+2,y-2,str(peak['rank']),color=color,fontsize=9,clip_on=True)
            ax.set_title(row['model']+' '+row['role'],fontsize=9)
        ax=axes[i//4,i%4]
        ax.add_patch(Rectangle((-.5,41.5),192,108,fill=False,edgecolor='white',linestyle=':',linewidth=.8))
        ax.set_xlim(-.5,191.5);ax.set_ylim(191.5,-.5)
        ax=zaxes[i//4,i%4];ax.set_xlim(hx-18,hx+18);ax.set_ylim(hy+18,hy-18)
        ratio=row['activation']['neighborhoods']['0.01']['maximum_relative_to_global_peak']
        ax.set_title(row['model']+' '+row['role']+f'\nMax in 1% disk: {100*ratio:.3f}% of main peak',fontsize=9)
        # Weak raw local peaks are displayed in the zoom even when outside Top-5.
        for peak in row['raw_peaks']:
            x,y=peak['heatmap_xy']
            if abs(x-hx)<=18 and abs(y-hy)<=18:ax.scatter(x,y,s=12,c='white',marker='+')
    sheet=Image.new('RGB',(2560,840),'#14232c')
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%4)*640,(i//4)*420))
    sheet.save(folder/'top5_native_comparison.jpg',quality=96)
    fig.suptitle('Top-5 NMS peaks; rank1=original argmax. Green circles: GT and 1%/5% diagonal tolerance. Log10 relative probability.')
    fig.subplots_adjust(left=.04,right=.92,top=.90,bottom=.06,wspace=.25,hspace=.30)
    fig.colorbar(artist,cax=fig.add_axes([.945,.13,.012,.70]),label='log10(probability / channel maximum)')
    fig.savefig(folder/'heatmaps_top5.png',dpi=160);plt.close(fig)
    zoom.suptitle('GT neighborhoods: white +=raw local peaks (including tiny responses); numbered crosses=Top-5')
    zoom.subplots_adjust(left=.04,right=.92,top=.88,bottom=.06,wspace=.25,hspace=.36)
    zoom.colorbar(artist,cax=zoom.add_axes([.945,.13,.012,.70]),label='log10(probability / channel maximum)')
    zoom.savefig(folder/'gt_neighborhoods.png',dpi=160);plt.close(zoom)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=(ROOT/args.output).resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Outputs must be isolated')
    plan=read_json(out/'analysis_plan.json')
    if plan['top_k']!=5 or plan['nms_radius_heatmap_pixels']!=6:raise ValueError('Unexpected fixed diagnostic rule')
    frozen_plan=digest(out/'analysis_plan.json')
    folder=out/'analysis';folder.mkdir(exist_ok=False)
    row=read_json(out/'holdout_input.json')
    if row['image_id']!='phase3a_random_f000666' or row['court_group']!='local_court_recordings_unverified':raise ValueError('Wrong diagnostic input')
    dataset=V2Dataset([row],384);tr=dataset.samples[0]['transform'];gt=np.asarray(row['targets']['xy'])
    coord=coordinate_checks(tr,gt);write_json(folder/'coordinate_checks.json',coord)
    diagonal=float(np.hypot(row['width'],row['height']))
    yy,xx=np.mgrid[:192,:192];grid=heatmap_to_native(np.stack([xx,yy],axis=-1),tr,(192,192))
    content=(grid[:,:,0]>=0)&(grid[:,:,0]<1920)&(grid[:,:,1]>=0)&(grid[:,:,1]<1080)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    rows=[];probabilities={};weight_checks={};summary={}
    for mode,run in RUNS.items():
        checkpoint=run/'best_diagnostic.pt';before=digest(checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['config']['model_ids']!=list(ROLES) or saved['config']['input_size']!=384:raise ValueError('Wrong checkpoint schema')
        model=ResNet18Heatmaps(16,initialize_pretrained=False).eval();model.load_state_dict(saved['model_state']);model.requires_grad_(False)
        state=state_fingerprint(model);logits,_=model(dataset[0]['image'][None]);argmax,scores=decode(logits[0],tr)
        old=read_json(run/'result.json')['diagnostic_holdout']['selected']['images'][0]
        if not np.array_equal(argmax,np.asarray(old['predictions'])) or not np.array_equal(scores,np.asarray(old['peak_scores'],np.float32)):
            raise ValueError('Original decoding does not reproduce earlier predictions')
        p=logits[0].flatten(1).softmax(-1).reshape(4,192,192).numpy();probabilities[mode]=p
        mode_rows=[]
        for i,role in enumerate(ROLES):
            peaks,raw=separated_local_peaks(p[i],6)
            kept=decorate(peaks,tr,p[i].shape,gt[i],diagonal);raw=decorate(raw,tr,p[i].shape,gt[i],diagonal)
            if not kept:raise ValueError('No positive mode in a trained heatmap')
            top=kept[:5]
            if not np.array_equal(top[0]['native_xy'],argmax[i]) or top[0]['score']!=float(scores[i]):raise ValueError('Top-1 must equal unchanged argmax')
            nearest=min(top,key=lambda q:q['pixel_error']);all_nearest=min(kept,key=lambda q:q['pixel_error'])
            activation=neighborhood(p[i],gt[i],np.asarray(coord['gt_heatmap'][i]),grid,content,raw,kept,diagonal)
            record=dict(model=mode,channel=i,role=role,gt_native=gt[i].tolist(),gt_heatmap=coord['gt_heatmap'][i],
                original_argmax_native=argmax[i].tolist(),top5=top,nearest_top5=nearest,
                top5_pck1=any(q['pck1'] for q in top),top5_pck5=any(q['pck5'] for q in top),
                first_top5_rank_pck1=next((q['rank'] for q in top if q['pck1']),None),
                first_top5_rank_pck5=next((q['rank'] for q in top if q['pck5']),None),
                nearest_separated_peak_any_rank=all_nearest,activation=activation,
                separated_peak_count=len(kept),raw_local_peak_count=len(raw),raw_peaks=raw,all_nms_peaks=kept)
            for q in top:q['score_relative_to_argmax']=q['score']/float(p[i].max())
            rows.append(record);mode_rows.append(record)
        cross=np.array([[min(np.linalg.norm(np.asarray(q['native_xy'])-point) for q in rec['top5']) for point in gt] for rec in mode_rows])
        summary[mode]=dict(top1_pck1=sum(r['top5'][0]['pck1'] for r in mode_rows)/4,top1_pck5=sum(r['top5'][0]['pck5'] for r in mode_rows)/4,top5_oracle_recall1=sum(r['top5_pck1'] for r in mode_rows)/4,
            top5_oracle_recall5=sum(r['top5_pck5'] for r in mode_rows)/4,
            all_four_have_same_channel_top5_candidate_at1=all(r['top5_pck1'] for r in mode_rows),
            all_four_have_same_channel_top5_candidate_at5=all(r['top5_pck5'] for r in mode_rows),
            cross_channel_top5_min_distances_px=cross.tolist(),
            cross_channel_warning='Off-diagonal coverage is a diagnostic upper bound, not a semantic reassignment or valid joint quadrilateral.',
            top5_warning='Ground-truth-scored candidate recall, not automatically selected prediction accuracy')
        weight_checks[mode]=dict(checkpoint_sha256=before,checkpoint_unchanged=digest(checkpoint)==before,
            frozen_state_unchanged=state_fingerprint(model)==state,original_predictions_reproduced=True)
    write_json(folder/'per_landmark.json',checkpoint_metadata(rows));write_json(folder/'summary.json',checkpoint_metadata(summary))
    np.savez_compressed(folder/'original_heatmaps.npz',**probabilities)
    visuals(folder,read_image(row['image_path']),rows,probabilities,tr)
    write_json(folder/'execution_checks.json',dict(weights=weight_checks,optimizer_steps=0,model_forwards=2,
        plan_sha256=frozen_plan,plan_unchanged=digest(out/'analysis_plan.json')==frozen_plan,
        source_image_unchanged=digest(row['image_path'])==row['image_sha256'],annotation_unchanged=digest(row['annotation_path'])==row['annotation_sha256']))
    for mode,value in summary.items():print(mode,value)


if __name__=='__main__':main()
