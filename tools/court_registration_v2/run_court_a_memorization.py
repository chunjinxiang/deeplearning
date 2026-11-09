"""Court A-only 1 -> 2 -> 5 training diagnostic; no official gate overrides."""
from pathlib import Path
import argparse
import random
import sys
from itertools import permutations
from html import escape

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image,ImageDraw,ImageFont

from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,digest,read_image
from courtvision.court_registration_v2.phase4 import DEFAULT_REGISTRY,CODE_PATHS,output_directory
from courtvision.court_registration_v2.learning import ROLES,V2Dataset,readiness,decode,image_metrics
from courtvision.court_registration_v2.memorization import eligible_court_a,train_stage
from courtvision.landmark_transfer import ResNet18Heatmaps,official_weights_path
from courtvision.landmark_cnn import to_canvas,from_canvas

ORDER = ['img_7e6dd54e9e1526bb877c','phase3a_all_angle2_2_f037588',
         'phase3a_img3110_f000060','phase3a_img3110_f000150','phase3a_random_f000666']


def checked_court_a(registry):
    rows,audit=eligible_court_a(registry)
    if len(rows)!=5 or {r['image_id'] for r in rows}!=set(ORDER):
        raise ValueError('Need exactly the five permission-cleared reviewed Court A training images')
    group=next(g for g in registry['groups'] if g['court_group_id']==audit['court_group'])
    evidence=read_json(group['usage_evidence'])
    if evidence.get('usage_status')!='cleared' or evidence.get('review_status')!='reviewed':
        raise ValueError('Court A evidence is not reviewed for the requested use')
    if evidence.get('court_group_id')!=audit['court_group'] or not evidence.get('user_authorization'):
        raise ValueError('Court A authorization evidence is missing or for another group')
    declared={r['image_id']:r for r in evidence['reviewed_images']}
    for row in rows:
        old=declared.get(row['image_id'])
        if not old or any(row[k]!=old[k] for k in ('image_sha256','annotation_sha256')):
            raise ValueError('Image/annotation differs from reviewed provenance evidence')
    return sorted(rows,key=lambda r:ORDER.index(r['image_id'])),audit,evidence


def identity_diagnostics(result,rows):
    details=[]
    for row,metric in zip(rows,result['per_image']):
        gt=np.asarray(row['targets']['xy']);pred=np.asarray(metric['predictions'])
        distance=np.linalg.norm(pred[:,None,:]-gt[None,:,:],axis=2)
        best=min(permutations(range(4)),key=lambda p:sum(distance[i,p[i]] for i in range(4)))
        details.append(dict(image_id=row['image_id'],nearest_gt_for_each_prediction=distance.argmin(1).tolist(),
            best_assignment=list(best),semantic_assignment_identity=best==(0,1,2,3),
            note='Diagnostic only: predictions are never relabeled and primary errors use the original channel IDs.'))
    return details


def render_stage(dataset,folder,result,config):
    native=folder/'overlays';native.mkdir(exist_ok=False)
    tiles=[]
    for i,row in enumerate(dataset.records):
        source=Image.fromarray(cv2.cvtColor(read_image(row['image_path']),cv2.COLOR_BGR2RGB))
        w,h=source.size;font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',min(32,max(18,w//75)))
        for state,metric in [('before',result['initial']['per_image'][i]),('after',result['selected']['per_image'][i])]:
            overlay=Image.new('RGB',(w,h+230),'#14232c');overlay.paste(source,(0,110));d=ImageDraw.Draw(overlay)
            d.text((18,12),f'{state.upper()} | {row["image_id"]} | SAME TRAINING IMAGE',font=font,fill='white')
            d.text((18,60),'Green circle = ground truth; orange cross = prediction. Numbers are fixed semantic channel IDs.',font=font,fill='white')
            for j,(gt,pred) in enumerate(zip(row['targets']['xy'],metric['predictions'])):
                x,y=gt;y+=110
                d.ellipse((x-9,y-9,x+9,y+9),outline='#56ff72',width=3)
                d.text((x+12,y+5),'GT'+str(j),font=font,fill='#56ff72',stroke_width=1,stroke_fill='black')
                x,y=pred
                if 0<=x<w and 0<=y<h:
                    y+=110;d.line((x-10,y-10,x+10,y+10),fill='#ffab40',width=3)
                    d.line((x-10,y+10,x+10,y-10),fill='#ffab40',width=3)
                    d.text((x+12,y-40),'P'+str(j),font=font,fill='#ffab40',stroke_width=1,stroke_fill='black')
            d.text((18,h+130),'Errors P0/P1/P2/P3: '+', '.join(f'{metric["errors"][role]["pixel_error"]:.2f}px' for role in ROLES),font=font,fill='white')
            d.text((18,h+178),'TRAINING MEMORIZATION ONLY - no held-out evaluation or metric calibration',font=font,fill='#ffbd72')
            overlay.save(native/f'{row["image_id"]}_{state}.png')
            tile=overlay.copy();tile.thumbnail((900,600));tiles.append(tile)
    sheet=Image.new('RGB',(1800,len(dataset)*620),'#14232c')
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%2)*900,(i//2)*620))
    sheet.save(folder/'before_after.jpg',quality=95)
    history=read_json(folder/'history.json');step=[r['step'] for r in history]
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].plot(step,[r['heatmap_loss'] for r in history],label='Heatmap CE')
    axes[0].plot(step,[r['total_loss'] for r in history],label='Total');axes[0].legend();axes[0].set_ylabel('Training loss')
    axes[1].plot(step,[r['mean_pixel_error'] for r in history]);axes[1].set_ylabel('Mean native pixel error')
    axes[2].plot(step,[100*r['pck1'] for r in history],label='PCK@1%')
    axes[2].plot(step,[100*r['pck5'] for r in history],label='PCK@5%');axes[2].legend();axes[2].set_ylabel('Training PCK (%)')
    for ax in axes:ax.set_xlabel('Additional optimizer steps in this stage');ax.grid(alpha=.2)
    fig.suptitle(folder.name+' - training-only progressive memorization');fig.tight_layout()
    fig.savefig(folder/'training_curves.png',dpi=150);plt.close(fig)
    saved=torch.load(folder/'best_diagnostic.pt',map_location='cpu',weights_only=True)
    model=ResNet18Heatmaps(16,initialize_pretrained=False).eval();model.load_state_dict(saved['model_state'])
    with torch.no_grad():
        logits,_=model(torch.stack([dataset[i]['image'] for i in range(len(dataset))]))
        prob=logits.flatten(2).softmax(-1).reshape_as(logits).numpy()
    np.savez_compressed(folder/'selected_heatmaps.npz',probability=prob)
    fig,axes=plt.subplots(len(dataset),4,figsize=(14,3.4*len(dataset)),squeeze=False)
    secondary=[]
    for i,row in enumerate(dataset.records):
        tr=dataset.samples[i]['transform'];gt=(to_canvas(row['targets']['xy'],tr)+.5)/2-.5
        pred=(to_canvas(result['selected']['per_image'][i]['predictions'],tr)+.5)/2-.5
        for j,role in enumerate(ROLES):
            ax=axes[i,j];p=prob[i,j];relative=p/p.max()
            artist=ax.imshow(np.log10(np.maximum(relative,1e-5)),cmap='magma',vmin=-5,vmax=0)
            ax.scatter(*gt[j],s=40,facecolors='none',edgecolors='lime');ax.scatter(*pred[j],s=25,c='cyan',marker='x')
            ax.add_patch(Rectangle(((tr['left']+.5)/2-.5,(tr['top']+.5)/2-.5),
                 tr['resized_width']/2,tr['resized_height']/2,fill=False,edgecolor='white',linestyle='--',linewidth=.7))
            ax.set_title(f'{i}: {role}',fontsize=8);ax.set_xlim(-.5,191.5);ax.set_ylim(191.5,-.5)
            yy,xx=np.mgrid[:192,:192];py,px=np.unravel_index(p.argmax(),p.shape)
            away=(xx-px)**2+(yy-py)**2>64
            secondary.append(dict(image_id=row['image_id'],role=role,secondary_to_main_ratio=float(relative[away].max())))
    fig.suptitle('Selected training checkpoint: log-relative heatmaps; green GT, cyan prediction; dashed image extent')
    fig.tight_layout();fig.savefig(folder/'heatmaps.png',dpi=150);plt.close(fig)
    write_json(folder/'identity_checks.json',identity_diagnostics(result['selected'],dataset.records))
    write_json(folder/'secondary_peaks.json',secondary)


def write_report(out,summary):
    blocks=[]
    for name,r in summary['stages'].items():
        a=r['initial'];b=r['selected']
        blocks.append(f'''<h2>{name}: {r['status']}</h2><p>{r['optimizer_steps']} additional steps; {r['total_optimizer_steps']} cumulative steps. Selected stage step {r['selected_step']}. Stop: {r['stop_reason']}.</p>
<table><tr><th>Metric on this stage's training images</th><th>Stage start</th><th>Selected checkpoint</th></tr>
<tr><td>Heatmap loss</td><td>{a['heatmap_loss']:.6f}</td><td>{b['heatmap_loss']:.6f}</td></tr>
<tr><td>Total loss</td><td>{a['total_loss']:.6f}</td><td>{b['total_loss']:.6f}</td></tr>
<tr><td>Mean native pixel error</td><td>{a['mean_pixel_error']:.3f}</td><td>{b['mean_pixel_error']:.3f}</td></tr>
<tr><td>NME (image diagonal)</td><td>{a['nme']:.6f}</td><td>{b['nme']:.6f}</td></tr>
<tr><td>PCK@1% / PCK@5%</td><td>{100*a['pck1']:.1f}% / {100*a['pck5']:.1f}%</td><td>{100*b['pck1']:.1f}% / {100*b['pck5']:.1f}%</td></tr>
<tr><td>All four corners / images</td><td>{a['all_four_success']}/{a['images']}</td><td>{b['all_four_success']}/{b['images']}</td></tr>
<tr><td>Padding peaks / close corner pairs</td><td>{len(a['padding_peaks'])} / {len(a['close_corner_pairs'])}</td><td>{len(b['padding_peaks'])} / {len(b['close_corner_pairs'])}</td></tr></table>
<p><a href="{name}/best_diagnostic.pt">Diagnostic checkpoint</a> | <a href="{name}/result.json">Per-image/per-corner results</a> | <a href="{name}/identity_checks.json">Semantic identity checks</a> | <a href="{name}/optimizer_steps.json">Every optimizer step</a></p>
<img src="{name}/training_curves.png"><p><a href="{name}/before_after.jpg">Open original-versus-predicted training comparison</a></p><img src="{name}/before_after.jpg"><img src="{name}/heatmaps.png">''')
    status=summary['status'];count=summary['optimizer_steps']
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Court A real memorization</title>
<style>body{{font:17px/1.5 Segoe UI,Arial;max-width:1250px;margin:32px auto;padding:0 22px;color:#203040}}h1,h2{{color:#17614a}}td,th{{border:1px solid #ccd6dd;padding:9px;text-align:left}}table{{border-collapse:collapse;width:100%}}img{{max-width:100%}}pre{{background:#edf3f6;padding:14px;overflow:auto}}</style>
<h1>{status}: real Court A training-only memorization</h1><p><strong>{count} actual optimizer steps.</strong> One continuous model/optimizer curriculum: one image, then two, then five, proceeding only after a passed stage. Each later stage starts from the previous stage's last weights; these are not independent fresh model comparisons.</p>
<h2>Provenance and scope</h2><p>The user stated that Court A is original self-recorded footage and explicitly requested training on it. This is recorded as user-attested experiment authorization, not independently certified ownership or a public distribution license. All three current video SHA256 values matched the existing manifests. All five reviewed PNG images matched decoded source frames pixel-for-pixel. <a href="../court_a_provenance_20261109/source_verification.json">Source evidence</a> | <a href="../../../data/court_registration_v2/provenance/court_a_user_attestation_20261109.json">Recorded user attestation</a>.</p>
<p>Stage 1: IMG_3110.MOV frame 0. Stage 2: add all(angle2) (2).MOV frame 37588. Stage 5: add IMG_3110 frames 60/150 and random.MOV frame 666. Every image is the same physical Court A and stays in training. No test1, test5, held-out or stock images are loaded by this runner. No court dimensions were assumed.</p>
<h2>Fixed experiment</h2><p>Existing ImageNet ResNet18, frozen backbone including BatchNorm; existing 16-channel multiscale decoder, four 192 x 192 heatmaps; exact 384 x 384 letterboxing and ImageNet normalization. Seed 42; AdamW lr 0.001, weight decay 0.0001; full-stage batches 1/2/5; gradient clipping at 5. Gaussian spatial cross-entropy plus the existing 0.1 experimental visibility loss. <strong>All random augmentation disabled.</strong> Frozen feature caching is checked against the direct image path.</p>
<p>Stopping: two consecutive checks with every corner within 1% of native-image diagonal, valid complete quadrilateral for every image, mean canvas error at most 2 px, maximum at most 3 px, no padding peaks and no close-pair collapse. Maximum 400 updates per stage; 150-update plateau limit. Selection uses training metrics only. Checkpoint reload must reproduce predictions; gradients, optimizer counters and unchanged backbone fingerprints are checked.</p>
{''.join(blocks)}
<h2>Interpretation</h2><p>{escape(summary['interpretation'])} All examples are training data from one physical venue. This experiment measures memorization and training-pipeline function, not generalization. Three IMG_3110 frames are correlated. Visibility-negative examples are absent and visibility probabilities remain unvalidated.</p>
<p>Primary metrics use the exact named corner identities, with no post-hoc permutation. The separate assignment check only diagnoses swaps. Low-amplitude secondary heatmap responses may persist despite correct argmax coordinates; see each stage's secondary_peaks.json. No homography or metric calibration claim is made.</p>
<h2>Conservative future augmentation proposal (not applied here)</h2><ul><li>Training only: translation up to +/-3% of image width/height; uniform scale 0.95-1.05; brightness +/-8% and contrast 0.92-1.08.</li><li>Transform all four corner coordinates with the same affine matrix, then apply the existing letterbox transform and regenerate Gaussians.</li><li>If augmentation crops a point, mask its coordinate and visibility losses for that sample. Do not convert it into a real not_visible label or modify source annotations.</li><li>No flips, rotations, shear, perspective warp, random erasing or independent x/y stretching in the first baseline. Validation remains deterministic and unchanged.</li><li>Compare against a no-augmentation control using the same court-group splits; evaluate cropping masks and overlay transformed labels before a real run.</li></ul>
<p>This is a starting configuration to test, not an established accuracy improvement. CourtVision's earlier augmentation experiment did not demonstrate improved generalization. More augmentation cannot establish unseen-court identity or compensate for a one-image validation estimate.</p>
<h2>Official baseline remains separate</h2><p>Only Court A usage-review metadata was legitimately updated, with a backup and user-attestation evidence. Official gate code, splits, annotations and teammate modules are unchanged. The historical frozen preparation bundle is preserved but stale against the updated registry hash; prepare a new bundle later rather than rewriting its lock.</p>
<p>Remaining official gates: 8 training/3 validation images versus 6/1 currently; test1/test5 physical independence reviews; test1/test5 usage evidence. Court A's previously unresolved usage review is now recorded. Do not move same-court frames across splits or use test3 for development.</p>
<h2>Artifacts and reproduction</h2><p><a href="configuration.json">Reproducible configuration</a> | <a href="summary.json">Summary</a> | <a href="training_manifest.json">Exact inputs and masks</a> | <a href="coordinate_checks.json">Coordinate sanity checks</a> | <a href="official_readiness.json">Unchanged official gate results</a></p>
<pre>.venv\\Scripts\\python.exe -B tools/court_registration_v2/run_court_a_memorization.py --output outputs/court_registration_v2/real_court_memorization_repeat</pre>
<p>Use a new output directory. No commits or pushes.</p></html>'''
    (out/'report.html').write_text(html,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    args=parser.parse_args();out=output_directory(args.output)
    registry=read_json(DEFAULT_REGISTRY);rows,audit,evidence=checked_court_a(registry)
    protect=[ROOT/f for f in CODE_PATHS]+[DEFAULT_REGISTRY,DATA/'workflow_policy.json']
    protect+=list((DATA/'annotations').glob('*.json'))
    protect+=[Path(row['image_path']) for row in rows]
    protect+=[ROOT/'data/court_registration_v2/provenance/court_a_user_attestation_20261109.json']
    protected={str(p):digest(p) for p in protect}
    out.mkdir(parents=True);write_json(out/'protected_files.json',protected)
    write_json(out/'training_manifest.json',rows);write_json(out/'authorization_audit.json',audit)
    # Metadata-only baseline check; does not load stock/validation/test images.
    old_index=read_json(ROOT/'outputs/court_registration_v2/phase4_prepared_20261109/development_index.json')
    write_json(out/'official_readiness.json',readiness(registry,old_index))
    seed=42;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=dict(purpose='REAL_COURT_A_TRAINING_ONLY_MEMORIZATION',source='permission_cleared_court_a',
        official_baseline=False,seed=seed,input_size=384,decoder_channels=16,model_ids=list(ROLES),
        max_steps=400,evaluate_every=10,plateau_patience=150,learning_rate=.001,weight_decay=.0001,
        visibility_loss_weight=.1,augmentation='none',stage_sizes=[1,2,5],stage_initialization='Continue previous last model and optimizer state',
        device=str(device),torch_version=str(torch.__version__),pretrained_sha256=digest(official_weights_path()),
        registry_sha256=digest(DEFAULT_REGISTRY),script_sha256=digest(__file__),
        diagnostic_module_sha256=digest(ROOT/'courtvision/court_registration_v2/memorization.py'))
    write_json(out/'configuration.json',config)
    dataset=V2Dataset(rows,384);checks=[]
    for i,row in enumerate(rows):
        tr=dataset.samples[i]['transform'];xy=np.asarray(row['targets']['xy'],np.float32)
        error=float(np.abs(from_canvas(to_canvas(xy,tr),tr)-xy).max())
        oracle,_=decode(torch.log(dataset[i]['heatmaps'].clamp_min(1e-30)),tr);m=image_metrics(oracle,row)
        assert error<.001 and all(e['pck1'] for e in m['errors'].values())
        checks.append(dict(image_id=row['image_id'],roundtrip_max_native_px=error,oracle_metrics=m))
    write_json(out/'coordinate_checks.json',checks)
    model=ResNet18Heatmaps(16,initialize_pretrained=True).to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    stages={};total=0
    for size in (1,2,5):
        subset=V2Dataset(rows[:size],384);name=f'stage_{size:02d}_images'
        result=train_stage(model,optimizer,subset,out/name,config,prior_steps=total)
        total+=result['optimizer_steps'];stages[name]=result
        render_stage(subset,out/name,result,config)
        write_json(out/'progress.json',dict(optimizer_steps=total,completed_stages={k:v['status'] for k,v in stages.items()}))
        if result['status']!='PASS':break
    status='PASS' if len(stages)==3 and all(r['status']=='PASS' for r in stages.values()) else 'FAIL'
    summary=dict(status=status,optimizer_steps=total,stages=stages,real_training_images=len(rows),
        validation_images_used=0,held_out_images_used=0,stock_images_used=0,augmentation='none',
        interpretation=('Real-image memorization succeeds on all five reviewed Court A examples. The existing frozen pretrained features and decoder can fit their named pixel targets; '
            'there is no evidence here of a fundamental loss, coordinate-transform or optimizer failure. Real generalization remains untested.'
            if status=='PASS' else 'A real-image stage did not satisfy the predeclared memorization criteria. Inspect losses, per-role errors, identity assignments and heatmaps before proposing more data or model capacity.'))
    write_json(out/'summary.json',summary);write_report(out,summary)
    assert all(digest(p)==h for p,h in protected.items())
    write_json(out/'integrity_after.json',dict(protected_files_unchanged=len(protected),official_gate_code_unchanged=True,
        annotation_coordinates_unchanged=True,splits_unchanged=True,optimizer_steps=total))
    print('REAL COURT A',status,'total optimizer steps',total,flush=True)


if __name__=='__main__':main()
