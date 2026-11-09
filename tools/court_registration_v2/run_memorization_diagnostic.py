"""Run isolated training-only memorization; official baseline gates stay unchanged."""
from pathlib import Path
import argparse
import random
import sys
import time
from html import escape

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from courtvision.court_registration_v2.core import ROOT,DATA,path,read_json,write_json,digest,read_image
from courtvision.court_registration_v2.phase4 import DEFAULT_REGISTRY,CODE_PATHS,output_directory
from courtvision.court_registration_v2.learning import ROLES,V2Dataset,readiness,decode,image_metrics
from courtvision.court_registration_v2.memorization import eligible_court_a,SyntheticDataset,train_stage
from courtvision.landmark_cnn import to_canvas,from_canvas
from courtvision.landmark_transfer import ResNet18Heatmaps,official_weights_path


def draw_overlay(row,metrics,title,destination):
    image=Image.fromarray(cv2.cvtColor(read_image(row['image_path']),cv2.COLOR_BGR2RGB))
    w,h=image.size;canvas=Image.new('RGB',(w,h+160),'#15232e');canvas.paste(image,(0,70))
    d=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',max(14,w//50))
    d.text((12,8),title,font=font,fill='white')
    d.text((12,36),'Green circle = GT; orange cross = predicted. P0/P1 baseline; P2/P3 free throw.',font=font,fill='white')
    for i,(gt,pred) in enumerate(zip(row['targets']['xy'],metrics['predictions'])):
        x,y=gt;y+=70
        d.ellipse((x-6,y-6,x+6,y+6),outline='#4eff70',width=2)
        d.text((x+8,y+5),'GT'+str(i),font=font,fill='#4eff70',stroke_width=1,stroke_fill='black')
        x,y=pred
        if 0<=x<w and 0<=y<h:
            y+=70;d.line((x-7,y-7,x+7,y+7),fill='#ff9d37',width=2)
            d.line((x-7,y+7,x+7,y-7),fill='#ff9d37',width=2)
            d.text((x+8,y-22),'P'+str(i),font=font,fill='#ff9d37',stroke_width=1,stroke_fill='black')
    values=[metrics['errors'][role]['pixel_error'] for role in ROLES]
    d.text((12,h+85),'Errors P0/P1/P2/P3: '+', '.join(f'{v:.2f}px' for v in values),font=font,fill='white')
    d.text((12,h+120),'TRAINING MEMORIZATION ONLY - no generalization or metric calibration claim',font=font,fill='#ffbd72')
    canvas.save(destination)


def visuals(dataset,stage,result,config):
    folder=stage/'overlays';folder.mkdir(exist_ok=False)
    tiles=[]
    for i,row in enumerate(dataset.records):
        for state,metrics in [('before',result['initial']),('after',result['selected'])]:
            filename=folder/f"{row['image_id']}_{state}.png"
            draw_overlay(row,metrics['per_image'][i],f"{state.upper()} | {row['image_id']} | training image",filename)
            with Image.open(filename) as im:
                tile=im.copy();tile.thumbnail((650,650));tiles.append(tile)
    sheet=Image.new('RGB',(1300,len(dataset)*680),'#15232e')
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%2)*650,(i//2)*680))
    sheet.save(stage/'before_after.png')
    history=read_json(stage/'history.json');steps=[m['step'] for m in history]
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].plot(steps,[m['heatmap_loss'] for m in history],label='Heatmap CE')
    axes[0].plot(steps,[m['total_loss'] for m in history],label='Total');axes[0].legend();axes[0].set_ylabel('Training loss')
    axes[1].plot(steps,[m['mean_pixel_error'] for m in history]);axes[1].set_ylabel('Mean native-pixel error')
    axes[2].plot(steps,[100*m['pck1'] for m in history],label='PCK@1%')
    axes[2].plot(steps,[100*m['pck5'] for m in history],label='PCK@5%');axes[2].legend();axes[2].set_ylabel('Training PCK (%)')
    for ax in axes:ax.set_xlabel('Completed optimizer steps');ax.grid(alpha=.2)
    fig.suptitle('Training-only memorization - same images used for optimization and evaluation')
    fig.tight_layout();fig.savefig(stage/'training_curves.png',dpi=150);plt.close(fig)
    # Reload selected weights and visualize every channel, including padding.
    saved=torch.load(stage/'best_diagnostic.pt',map_location='cpu',weights_only=True)
    model=ResNet18Heatmaps(config['decoder_channels'],initialize_pretrained=False).eval()
    model.load_state_dict(saved['model_state'],strict=True)
    with torch.no_grad():
        logits,_=model(torch.stack([dataset[i]['image'] for i in range(len(dataset))]))
        probs=logits.flatten(2).softmax(-1).reshape_as(logits).numpy()
    np.savez_compressed(stage/'selected_heatmaps.npz',probability=probs)
    fig,axes=plt.subplots(len(dataset),4,figsize=(13,3*len(dataset)),squeeze=False)
    for i,row in enumerate(dataset.records):
        tr=dataset.samples[i]['transform']
        gt=(to_canvas(row['targets']['xy'],tr)+.5)/2-.5
        pred=(to_canvas(result['selected']['per_image'][i]['predictions'],tr)+.5)/2-.5
        for j,role in enumerate(ROLES):
            ax=axes[i,j];ax.imshow(probs[i,j],cmap='magma');ax.scatter(*gt[j],s=45,facecolors='none',edgecolors='lime')
            ax.scatter(*pred[j],s=35,c='cyan',marker='x');ax.set_title(row['image_id']+'\n'+role,fontsize=8)
            ax.set_xlim(-.5,191.5);ax.set_ylim(191.5,-.5)
    fig.suptitle('Selected checkpoint - per-channel probability (green GT, cyan prediction); includes padding')
    fig.tight_layout();fig.savefig(stage/'heatmaps.png',dpi=150);plt.close(fig)


def report_html(out,summary,config):
    stages=summary['stages'];source=summary['source'];audit=summary['authorization_audit']
    blocks=[]
    for name,r in stages.items():
        before=r['initial'];after=r['selected']
        blocks.append(f'''<h2>{escape(name)}: {r['status']}</h2><p>Actual optimizer steps: {r['optimizer_steps']}; selected checkpoint step: {r['selected_step']}. Stop: {r['stop_reason']}.</p>
<table><tr><th>Metric (same training inputs)</th><th>Before</th><th>Selected checkpoint</th></tr>
<tr><td>Heatmap loss</td><td>{before['heatmap_loss']:.6f}</td><td>{after['heatmap_loss']:.6f}</td></tr>
<tr><td>Total loss (heatmap + 0.1 visibility)</td><td>{before['total_loss']:.6f}</td><td>{after['total_loss']:.6f}</td></tr>
<tr><td>Mean pixel error</td><td>{before['mean_pixel_error']:.3f}</td><td>{after['mean_pixel_error']:.3f}</td></tr>
<tr><td>NME / native-image diagonal</td><td>{before['nme']:.6f}</td><td>{after['nme']:.6f}</td></tr>
<tr><td>PCK@1%</td><td>{100*before['pck1']:.2f}%</td><td>{100*after['pck1']:.2f}%</td></tr>
<tr><td>PCK@5%</td><td>{100*before['pck5']:.2f}%</td><td>{100*after['pck5']:.2f}%</td></tr>
<tr><td>All four / images</td><td>{before['all_four_success']}/{before['images']}</td><td>{after['all_four_success']}/{after['images']}</td></tr>
<tr><td>Padding peaks / close-corner pairs</td><td>{len(before['padding_peaks'])} / {len(before['close_corner_pairs'])}</td><td>{len(after['padding_peaks'])} / {len(after['close_corner_pairs'])}</td></tr></table>
<p><a href="{name}/result.json">Per-image/per-landmark metrics and checks</a> | <a href="{name}/best_diagnostic.pt">Selected diagnostic weights</a> | <a href="{name}/history.json">Measured history</a> | <a href="{name}/optimizer_steps.json">Every optimizer step</a></p>
<img src="{name}/training_curves.png"><img src="{name}/before_after.png"><img src="{name}/heatmaps.png">''')
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Isolated CourtVision memorization diagnostic</title>
<style>body{{font:17px/1.5 Segoe UI,Arial;max-width:1250px;margin:32px auto;padding:0 20px;color:#203040}}h1,h2{{color:#17614a}}td,th{{border:1px solid #ccd6dc;padding:8px;text-align:left}}table{{border-collapse:collapse;width:100%}}img{{max-width:100%}}pre{{background:#edf3f6;padding:15px;overflow:auto}}</style>
<h1>{summary['status']}: isolated training-only memorization</h1><p><strong>{summary['optimizer_steps']} actual optimizer steps.</strong> Inputs: {source}. No official training gate, dataset, annotation, teammate model or split was modified. No validation or held-out images were training inputs or evaluated by this experiment.</p>
<p>Court A audit: usage status <code>{escape(str(audit['usage_status']))}</code>; evidence <code>{escape(str(audit['usage_evidence']))}</code>; {audit['eligible_images']} eligible reviewed real images. {escape(audit['decision'])} This records the repository evidence without inventing permission. Synthetic images are original vector fixtures generated for this user-authorized diagnostic, not stock images or copied real frames.</p>
<p>Model: unchanged ImageNet-pretrained ResNet18 with the existing 16-channel multiscale skip decoder and four 192 x 192 heatmaps. Input 384 x 384 aspect-preserving letterbox; frozen backbone and BatchNorm; seed {config['seed']}; AdamW lr {config['learning_rate']}, weight decay {config['weight_decay']}; batch size equal to the tiny stage subset; clipping at norm 5. The frozen feature cache was verified against the direct image path before and after training. The loss and masking functions are the existing implementation.</p>
<p>Pass criterion fixed before optimization: all corners within 1% of image diagonal, all complete quadrilaterals correct, mean input-canvas error at most 2 px and maximum at most 3 px, zero padding peaks and no predicted pair within 1% diagonal. Require two consecutive checks. Limit {config['max_steps']} optimizer steps per stage and stop on a {config['plateau_patience']}-step training-metric plateau. Selection and stopping use training inputs only.</p>
{''.join(blocks)}
<h2>Pipeline checks and interpretation</h2><p>Optimizer state counters match executed steps; trainable weights changed; pretrained backbone fingerprints did not change. All required gradients were finite, with no backbone gradients. Checkpoint reload reproduced the selected metrics. Native-to-letterbox-to-native round trips and Gaussian heatmap decoding passed; see <a href="coordinate_checks.json">coordinate checks</a>. Exact unknown-target masking is regression-tested separately.</p>
<p>The synthetic inputs include two distinct perspective/orientation views, one landscape and one portrait, exercising both padding directions. Their known targets are reference-path intersections generated analytically. They do not assert metric NBA/FIBA dimensions or replace reviewed real stripe-edge annotations. Visibility has only positive examples, so visibility scores remain unvalidated.</p>
<p>{escape(summary['interpretation'])}</p><p>Court A expansion: {escape(summary['court_a_expansion'])}</p>
<h2>Minimum remaining official-baseline tasks</h2><ol><li>Evidence-backed permission review for Court A and any other real source used. Then run this same training-only diagnostic on 1-2 eligible reviewed Court A images and expand to its five reviewed examples if it passes.</li><li>The unchanged official gate still needs 8 reviewed training images (currently 6) and 3 validation images (currently 1), with training spanning at least two verified court groups and a complete validation quadrilateral. This is a project-policy minimum, not a requirement for the synthetic sanity check.</li><li>Resolve the recorded physical-identity/independence checks for test1/test5 and usage evidence for all active real groups. Keep test2 quarantined, test4 excluded and test3 reserved.</li><li>Prepare a new hashed official bundle after legitimate updates. Use training and validation only as assigned; a one-image validation score remains descriptive, not a generalization estimate.</li></ol>
<p>No larger architecture or new annotation campaign is warranted just to test optimizer mechanics. Synthetic memorization success supports the implementation path; it does not establish success on real courts or unseen views.</p>
<h2>Reproduce</h2><pre>.venv\\Scripts\\python.exe -B tools/court_registration_v2/run_memorization_diagnostic.py --output outputs/court_registration_v2/memorization_diagnostic_repeat</pre>
<p>Choose a new directory. Source selection fails closed to synthetic unless the existing Court A group has real confirmed usage evidence; stock, validation and held-out sources cannot enter this runner. <a href="configuration.json">Configuration</a> | <a href="summary.json">Summary</a> | <a href="protected_files.json">Original-file fingerprints</a>. Diagnostic checkpoints must not be substituted for official production/calibration models. No commit or push.</p></html>'''
    (out/'report.html').write_text(html,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--max-steps',type=int,default=400)
    args=p.parse_args();out=output_directory(args.output)
    if not 1<=args.max_steps<=800:raise ValueError('Diagnostic steps must be in [1,800]')
    registry=read_json(DEFAULT_REGISTRY);rows,audit=eligible_court_a(registry)
    source='permission_cleared_court_a' if rows else 'synthetic_vector_fixtures'
    # Fingerprint code, reviewed annotations and split metadata, not held-out media.
    protect=[ROOT/f for f in CODE_PATHS]+[DEFAULT_REGISTRY,DATA/'workflow_policy.json']
    protect+=list((DATA/'annotations').glob('*.json'))
    protect+=list((DATA/'batches/phase3b_five_videos_20261109').glob('manifest*.json'))
    protected={str(f):digest(f) for f in protect}
    out.mkdir(parents=True);write_json(out/'protected_files.json',protected)
    seed=42;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=dict(purpose='ISOLATED_TRAINING_ONLY_DIAGNOSTIC',official_baseline=False,source=source,
        seed=seed,input_size=384,decoder_channels=16,model_ids=list(ROLES),max_steps=args.max_steps,
        evaluate_every=10,plateau_patience=150,learning_rate=.001,weight_decay=.0001,
        visibility_loss_weight=.1,augmentation='none',device=str(device),torch_version=str(torch.__version__),
        pretrained_weights_path=str(official_weights_path()),pretrained_sha256=digest(official_weights_path()),
        script_sha256=digest(__file__),module_sha256=digest(ROOT/'courtvision/court_registration_v2/memorization.py'))
    write_json(out/'configuration.json',config);write_json(out/'authorization_audit.json',audit)
    if rows:
        dataset=V2Dataset(rows[:2],384)
    else:
        dataset=SyntheticDataset(out/'synthetic_inputs',384,seed)
    coordinate_checks=[]
    for i,row in enumerate(dataset.records):
        tr=dataset.samples[i]['transform'];xy=np.asarray(row['targets']['xy'],np.float32)
        error=float(np.abs(from_canvas(to_canvas(xy,tr),tr)-xy).max())
        oracle,_=decode(torch.log(dataset[i]['heatmaps'].clamp_min(1e-30)),tr)
        metrics=image_metrics(oracle,row)
        assert error<.001 and all(v['pck1'] for v in metrics['errors'].values())
        coordinate_checks.append(dict(image_id=row['image_id'],roundtrip_max_px=error,oracle_metrics=metrics))
    write_json(out/'coordinate_checks.json',coordinate_checks)
    model=ResNet18Heatmaps(16,initialize_pretrained=True).to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    result=train_stage(model,optimizer,dataset,out/'tiny_subset',config)
    visuals(dataset,out/'tiny_subset',result,config)
    stages=dict(tiny_subset=result);total=result['optimizer_steps']
    expansion='NOT RUN: Court A has no permission-cleared real images in the current registry.'
    if rows and result['status']=='PASS' and len(rows)>2:
        larger=V2Dataset(rows,384)
        expanded=train_stage(model,optimizer,larger,out/'court_a_expansion',config,prior_steps=total)
        stages['court_a_expansion']=expanded;total+=expanded['optimizer_steps']
        visuals(larger,out/'court_a_expansion',expanded,config);expansion=expanded['status']
    elif rows:
        expansion='NOT RUN: initial diagnostic did not pass, or no additional eligible images.'
    status='PASS' if all(r['status']=='PASS' for r in stages.values()) else 'FAIL'
    summary=dict(status=status,source=source,optimizer_steps=total,stages=stages,authorization_audit=audit,
        court_a_expansion=expansion,official_gates_modified=False,validation_images_used=0,held_out_images_used=0,
        real_images_used=len(rows) if rows else 0,generalization_claim=False,
        interpretation=('The existing pretrained encoder/decoder, coordinate targets, gradients and optimizer can memorize the generated views. '
            'This removes a basic training-mechanics failure as the current explanation; real-image learnability remains untested.'
            if status=='PASS' and not rows else 'Inspect the stage metrics before drawing any conclusion beyond these training inputs.'))
    write_json(out/'summary.json',summary);report_html(out,summary,config)
    assert all(digest(f)==h for f,h in protected.items())
    write_json(out/'integrity_after.json',dict(protected_files_unchanged=len(protected),official_gates_unchanged=True,
        annotations_unchanged=True,validation_images_used=0,held_out_images_used=0))
    print('DIAGNOSTIC',status,'actual optimizer steps',total,'source',source,flush=True)


if __name__=='__main__':main()
