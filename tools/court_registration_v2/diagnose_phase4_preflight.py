"""Read-only Phase 4 mechanics diagnostics when the real-data training gate blocks.

No optimizer is instantiated. Backward passes inspect gradients only; model
weights and BatchNorm buffers are fingerprinted before/after. Random-decoder
predictions are initialization diagnostics, never trained-model results.
"""
from pathlib import Path
import argparse
from collections import defaultdict
from html import escape
import json
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from courtvision.court_registration_v2.core import ROOT, path, read_json, write_json, read_image, digest
from courtvision.court_registration_v2.phase4 import check_bundle, summary, output_directory, run_training
from courtvision.court_registration_v2.learning import readiness, V2Dataset, ROLES, decode, image_metrics
from courtvision.landmark_cnn import masked_losses, to_canvas, from_canvas
from courtvision.landmark_transfer import ResNet18Heatmaps, state_fingerprint


EXPECTED_TRAIN = {
    ('IMG_3110.MOV', 0), ('IMG_3110.MOV', 60), ('IMG_3110.MOV', 150),
    ('all(angle2) (2).MOV', 37588), ('random.MOV', 666), ('test1.mp4', 0),
}


def aggregate(rows):
    errors = [e for row in rows for e in row['errors'].values()]
    def stats(values):
        finite = [e for e in values if e['pixel_error'] is not None]
        return dict(observed=len(values), mean_pixel_error=float(np.mean([e['pixel_error'] for e in finite])) if finite else None,
            nme=float(np.mean([e['nme'] for e in finite])) if finite else None,
            pck1=sum(e['pck1'] for e in values)/len(values) if values else None,
            pck5=sum(e['pck5'] for e in values)/len(values) if values else None,
            nonfinite_failures=sum(e['failure'] for e in values))
    return dict(**stats(errors), images=len(rows),
        complete_four_success=sum(r['all_four_success_5pct'] for r in rows),
        complete_four_denominator=sum(r['complete_four_gt'] for r in rows),
        per_landmark={role: stats([r['errors'][role] for r in rows if role in r['errors']]) for role in ROLES})


def collapse_diagnostics(predictions, records):
    rows = []
    for prediction, record in zip(predictions, records):
        xy = np.asarray(prediction, float)
        threshold = .01*np.hypot(record['width'], record['height'])
        close = [dict(roles=[ROLES[i],ROLES[j]], distance_px=float(np.linalg.norm(xy[i]-xy[j])))
                 for i in range(4) for j in range(i+1,4) if np.linalg.norm(xy[i]-xy[j]) <= threshold]
        inside = ((xy[:,0]>=0)&(xy[:,0]<record['width'])&(xy[:,1]>=0)&(xy[:,1]<record['height']))
        rows.append(dict(image_id=record['image_id'], pairs_within_1pct_diagonal=close,
                         outside_image_roles=[ROLES[i] for i in range(4) if not inside[i]]))
    normalized = np.array([np.asarray(p)/[r['width'],r['height']] for p,r in zip(predictions,records)])
    return dict(per_image=rows, images_with_close_pair=sum(bool(r['pairs_within_1pct_diagonal']) for r in rows),
                normalized_coordinate_std_per_role={role:normalized[:,i].std(axis=0).tolist() for i,role in enumerate(ROLES)},
                interpretation='Initialization only: random decoder peaks cannot diagnose learned collapse or generalization.')


def overlay(record, result, destination):
    native = read_image(record['image_path'])
    rgb = Image.fromarray(cv2.cvtColor(native,cv2.COLOR_BGR2RGB))
    w,h=rgb.size; header=130; footer=190
    canvas = Image.new('RGB',(w,h+header+footer),'#16232e');canvas.paste(rgb,(0,header))
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',max(22,w//80))
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',max(18,w//100))
    draw.text((20,10),'INITIALIZATION ONLY - pretrained encoder, RANDOM decoder - 0 optimizer steps',font=font,fill='#ffb96b')
    draw.text((20,68),f"{record['recording_id']} / frame {record['frame_index']} | green circles GT; orange crosses predictions",font=small,fill='white')
    for i,(gt,pred) in enumerate(zip(record['targets']['xy'],result['predictions'])):
        x,y=gt; y+=header
        draw.ellipse((x-10,y-10,x+10,y+10),outline='#64ff71',width=3)
        draw.text((x+13,y-30),'GT'+str(i),font=small,fill='#64ff71',stroke_width=1,stroke_fill='black')
        px,py=pred
        if 0<=px<w and 0<=py<h:
            py+=header;draw.line((px-10,py-10,px+10,py+10),fill='#ffae44',width=4)
            draw.line((px-10,py+10,px+10,py-10),fill='#ffae44',width=4)
            draw.text((px+12,py-30),'P'+str(i),font=small,fill='#ffae44',stroke_width=1,stroke_fill='black')
        error=result['errors'][ROLES[i]]['pixel_error']
        draw.text((20,h+header+8+i*40),f"{i} {ROLES[i]} | predicted ({px:.1f}, {pred[1]:.1f}) | error {error:.1f} px" +
                  (' | OUTSIDE IMAGE / padding peak' if not (0<=px<w and 0<=pred[1]<h) else ''),font=small,fill='white')
    canvas.save(destination)


def make_report(output, report, records):
    init=report['initialization_metrics'];oracle=report['target_decode_oracle_metrics'];mechanics=report['mechanics']
    gates=''.join('<li>'+escape(s)+'</li>' for s in report['preflight']['blockers'])
    rows=''.join('<tr><td>'+escape(r['recording_id'])+'</td><td>'+str(r['frame_index'])+'</td><td>'+r['split']+'</td><td>'+escape(r['court_group'])+'</td></tr>' for r in records)
    examples=''.join('<p><a href="overlays/'+escape(r['image_id'])+'.png">'+escape(r['recording_id'])+' frame '+str(r['frame_index'])+'</a></p>' for r in records if r['split']=='train')
    def percent(value):return f'{100*value:.2f}%'
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase 4 diagnostic preflight</title>
<style>body{{font:17px/1.5 Segoe UI,Arial;max-width:1250px;margin:32px auto;padding:0 20px;color:#203040}}h1{{color:#824416}}td,th{{border:1px solid #ccd5dd;padding:9px;text-align:left}}table{{border-collapse:collapse}}img{{max-width:100%}}pre{{background:#edf2f5;padding:15px;overflow:auto}}code{{overflow-wrap:anywhere}}</style>
<h1>Mechanics PASS; actual training BLOCKED by existing gates</h1>
<p>Seed 42. Frozen ImageNet ResNet18, unchanged multiscale decoder, 384 x 384 letterbox and four 192 x 192 heatmaps. This diagnostic did not create an optimizer, update a parameter, run memorization, select a checkpoint or train a baseline. It did not weaken any gate.</p>
<h2>Exact preflight</h2><p>Preparation integrity passed. There are exactly six reviewed training images and one provisional validation image, all with four visible confirmed paint-corner targets. The validation record was checked for integrity only; no validation model predictions were computed. Held-out test3 and other held-out media were not accessed.</p><table><tr><th>Recording</th><th>Frame</th><th>Split</th><th>Court group</th></tr>{rows}</table>
<p>The existing <code>run_training</code> entry point was called and raised <code>NOT STARTED</code> before creating a run directory, model or optimizer. Exact unmet gates:</p><ul>{gates}</ul>
<p>The count thresholds are existing engineering policy, not mathematical prerequisites for memorizing six images. The usage entries are unverified registry records, not a new finding that private learning is prohibited. No permission declaration is invented or requested here.</p>
<h2>What the permitted checks establish</h2><ul><li>Three training-input forward/backward batches (batch size two) produced finite losses and finite gradients in all trainable decoder/head tensors. All trainable weight tensors received nonzero gradients. Spatial-softmax loss is invariant to a constant per-channel heatmap bias, so such bias gradients need not be nonzero.</li><li>All backbone parameters stayed frozen, no backbone gradients appeared, and a fingerprint of the entire model state including BatchNorm buffers remained identical.</li><li>Masked loss probes produced zero gradient in ignored coordinate and visibility channels, including an all-missing batch.</li><li>Ground-truth coordinate round trips and Gaussian-target decoding passed. The oracle tests the target pipeline, not model predictions.</li></ul>
<p><strong>This proves execution and gradient flow, not learnability.</strong> The requested memorization sanity check and short training run are both NOT RUN because they require real-data optimizer updates behind the same gate. No trained weights, loss progression or trained validation accuracy is available.</p>
<h2>Measurable diagnostics on the six training images only</h2><table><tr><th>Quantity</th><th>Random decoder initialization</th><th>Decode supplied target heatmaps (oracle)</th></tr>
<tr><td>Mean native-pixel error</td><td>{init['mean_pixel_error']:.2f} px</td><td>{oracle['mean_pixel_error']:.2f} px</td></tr>
<tr><td>NME / image diagonal</td><td>{init['nme']:.6f}</td><td>{oracle['nme']:.6f}</td></tr>
<tr><td>PCK@1%</td><td>{percent(init['pck1'])}</td><td>{percent(oracle['pck1'])}</td></tr>
<tr><td>PCK@5%</td><td>{percent(init['pck5'])}</td><td>{percent(oracle['pck5'])}</td></tr>
<tr><td>All four correct at 5%, valid quadrilateral</td><td>{init['complete_four_success']}/6</td><td>{oracle['complete_four_success']}/6</td></tr></table>
<p>Initialization mean masked heatmap loss: {mechanics['mean_initial_heatmap_loss']:.6f}; mean total loss with 0.1 auxiliary visibility weight: {mechanics['mean_initial_total_loss']:.6f}. These are evaluations at one unchanged parameter state. Variation between batches is not a learning curve. The input-resolution round-trip maximum error was {mechanics['maximum_coordinate_roundtrip_error_px']:.6f} native pixels.</p>
<p><a href="diagnostics.json">All per-image/per-landmark errors, masks, losses, gradient norms and reproducibility evidence</a>. There are no genuine visibility-negative targets in these four channels. Auxiliary visibility scores and peak probabilities are not calibrated confidence or evidence of correct visibility.</p>
<img src="initialization_losses.png" alt="Initial losses per image, same unchanged weights"><img src="initialization_contact_sheet.jpg" alt="Six training initialization overlays">
<h2>Prediction location and failure interpretation</h2><p>{report['collapse']['images_with_close_pair']} of 6 initialization images have at least one pair of predicted corners within 1% of the image diagonal. The JSON lists exact pairs and out-of-image/padding peaks. The decoder has never learned any court label: neither clustered predictions nor poor metrics can be attributed to learned collapse, underfitting, overfitting or domain shift yet. The finite gradients and oracle checks identify no coordinate-transform or gradient-flow blocker. They do not rule out optimization difficulties in a real memorization run.</p>
<p>Model limitations still to test: whether the frozen features/decoder can memorize the examples, heatmap resolution versus native pixel precision, and physical side identity. Dataset limitations already known: six correlated training images from two recorded groups, one validation image, unverified external physical independence, arbitrary venue-relative orientation anchors and no visibility negatives. No metrically accurate homography is claimed.</p>
<h2>Minimum next action under the unchanged gates</h2><p>Two additional reviewed coordinate-training images and two additional reviewed validation images satisfy the numerical shortfall (training must remain across at least two confirmed court groups; validation already has a complete quadrilateral). Existing pending development frames could meet counts if independently reviewed; more videos or a larger model are not mathematically necessary for the sanity check. Count thresholds alone do not verify independence or usefulness.</p>
<p>The two external court groups still need evidence-backed physical identity/independence review, and all three active groups need genuinely supported usage status/evidence recorded by the project. Nothing in this diagnostic changes those fields. test2 stays quarantined; test4 excluded; test3 reserved. An explicitly approved, narrowly scoped change to diagnostic policy would be a separate decision, not something this script silently supplies.</p>
<p>Once the gates are satisfied, the most informative next experiment is a fixed-seed training-only memorization check on a small reviewed subset, then the short frozen-backbone baseline if it passes. Keep the single-image validation result descriptive and never optimize on held-out data. No larger network or additional propagation experiment is justified by the present mechanics results.</p>
<h2>Artifacts and reproduction</h2>{examples}<p><a href="training_status.json">Explicit not-run training status</a> | <a href="protected_inputs.json">Input hashes</a> | <a href="configuration.json">Configuration and package versions</a></p>
<pre>.venv\\Scripts\\python.exe -B tools/court_registration_v2/diagnose_phase4_preflight.py --bundle outputs/court_registration_v2/phase4_prepared_20261109 --output outputs/court_registration_v2/phase4_diagnostic_preflight_repeat</pre>
<p>Choose a new output directory. No original annotation, manifest, checkpoint, notebook or teammate module was modified. No commits or pushes.</p></html>'''
    (output/'report.html').write_text(html,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',default='outputs/court_registration_v2/phase4_prepared_20261109')
    parser.add_argument('--output',required=True)
    args=parser.parse_args();out=output_directory(args.output)
    registry,records,config=check_bundle(args.bundle)
    ready=readiness(registry,records)
    if ready['can_train']:
        raise ValueError('This zero-update script is for blocked preflight only; use the authorized training workflow.')
    training=[r for r in records if r['split']=='train'];validation=[r for r in records if r['split']=='validation']
    assert len(training)==6 and {(r['recording_id'],r['frame_index']) for r in training}==EXPECTED_TRAIN
    assert len(validation)==1 and (validation[0]['recording_id'],validation[0]['frame_index'])==('test5.mp4',235)
    protected=read_json(path(args.bundle)/'lock.json')
    hashes={**protected['inputs'],**protected['code']}
    hashes[str(path(args.bundle)/'lock.json')]=digest(path(args.bundle)/'lock.json')
    out.mkdir(parents=True);(out/'overlays').mkdir()
    write_json(out/'protected_inputs.json',hashes)
    write_json(out/'reviewed_development_index.json',records)
    blocked_destination=out/'blocked_training_run'
    try:
        run_training(args.bundle,blocked_destination)
    except ValueError as exc:
        gate_message=str(exc)
        if not gate_message.startswith('NOT STARTED:'):raise
    else:
        raise AssertionError('Expected the unchanged training gate to block')
    assert not blocked_destination.exists()
    write_json(out/'training_status.json',dict(status='BLOCKED',memorization='NOT_RUN',baseline='NOT_RUN',
        gate_message=gate_message,optimizer_steps=0,training_history=[],trained_checkpoint=None,
        trained_training_metrics=None,validation_metrics=None,test_metrics=None))
    seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    dataset=V2Dataset(training,config['size'])
    model=ResNet18Heatmaps(config['decoder_channels'],initialize_pretrained=True)
    state_before=state_fingerprint(model);model.train()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(not m.training for m in model.backbone.modules() if isinstance(m,torch.nn.BatchNorm2d))
    gradients=[];initial_rows=[];oracle_rows=[];loss_rows=[];roundtrips=[]
    for start in range(0,len(dataset),2):
        indexes=list(range(start,min(start+2,len(dataset))))
        samples=[dataset[i] for i in indexes]
        batch={k:torch.stack([s[k] for s in samples]) for k in samples[0]}
        model.zero_grad(set_to_none=True)
        heat,visibility=model(batch['image'])
        a,b=masked_losses(heat,visibility,batch);total=a+.1*b
        assert torch.isfinite(total)
        total.backward()
        norms={name:float(p.grad.norm()) if p.grad is not None else None
               for name,p in model.named_parameters() if p.requires_grad}
        assert all(v is not None and np.isfinite(v) for v in norms.values())
        assert all(v>0 for name,v in norms.items() if name.endswith('.weight'))
        assert all(p.grad is None for p in model.backbone.parameters())
        gradients.append(dict(batch_image_ids=[training[i]['image_id'] for i in indexes],
                              total_loss=float(total.detach()),parameter_gradient_norms=norms))
        for j,i in enumerate(indexes):
            row=training[i];transform=dataset.samples[i]['transform']
            pred,peak=decode(heat[j],transform)
            metrics=image_metrics(pred,row)
            metrics.update(predictions=pred.tolist(),peak_scores=peak.tolist(),
                           auxiliary_visibility_scores=visibility[j].detach().sigmoid().tolist())
            initial_rows.append(metrics)
            gt=np.asarray(row['targets']['xy'],np.float32)
            roundtrips.append(float(np.max(np.abs(from_canvas(to_canvas(gt,transform),transform)-gt))))
            oracle,_=decode(torch.log(samples[j]['heatmaps'].clamp_min(1e-30)),transform)
            oracle_rows.append(image_metrics(oracle,row))
            aa,bb=masked_losses(heat[j:j+1].detach(),visibility[j:j+1].detach(),
                               {k:v[j:j+1] for k,v in batch.items()})
            loss_rows.append(dict(image_id=row['image_id'],heatmap_loss=float(aa),visibility_loss=float(bb),total_loss=float(aa+.1*bb)))
            overlay(row,metrics,out/'overlays'/f"{row['image_id']}.png")
        print(f'Checked unchanged-weight forward/backward batch {start//2+1}/3',flush=True)
    assert state_before==state_fingerprint(model)
    # Loss masking probe uses synthetic logits only, with no model updates.
    logits=torch.zeros(1,4,8,8,requires_grad=True);vis=torch.zeros(1,4,requires_grad=True)
    heat_target=torch.zeros_like(logits);heat_target[0,0,4,4]=1
    maskbatch=dict(heatmaps=heat_target,coordinate_mask=torch.tensor([[1,0,0,0]]),
                   visibility_target=torch.tensor([[1.,0.,0.,0.]]),visibility_mask=torch.tensor([[1,0,0,0]]))
    aa,bb=masked_losses(logits,vis,maskbatch);(aa+.1*bb).backward()
    assert logits.grad[:,1:].abs().sum()==0 and vis.grad[:,1:].abs().sum()==0
    logits.grad.zero_();vis.grad.zero_();maskbatch['coordinate_mask'].zero_();maskbatch['visibility_mask'].zero_()
    aa,bb=masked_losses(logits,vis,maskbatch);(aa+.1*bb).backward()
    assert float(aa+bb)==0 and logits.grad.abs().sum()==0 and vis.grad.abs().sum()==0
    oracle_metrics=aggregate(oracle_rows);assert oracle_metrics['pck1']==1 and max(roundtrips)<.001
    report=dict(status='MECHANICS_PASS_TRAINING_BLOCKED',preflight=ready,dataset=summary(records),
        exact_split_verified=True,optimizer_steps=0,training_started=False,memorization_passed=None,
        initialization_metrics=aggregate(initial_rows),initialization_images=initial_rows,
        target_decode_oracle_metrics=oracle_metrics,target_decode_oracle_images=oracle_rows,
        initial_losses=loss_rows,backward_probes=gradients,
        collapse=collapse_diagnostics([r['predictions'] for r in initial_rows],training),
        mechanics=dict(finite_nonzero_trainable_gradients=True,no_backbone_gradients=True,
            weights_and_buffers_unchanged=True,state_fingerprint_before=state_before,state_fingerprint_after=state_fingerprint(model),
            masked_gradient_checks='PASS',maximum_coordinate_roundtrip_error_px=max(roundtrips),
            mean_initial_heatmap_loss=float(np.mean([r['heatmap_loss'] for r in loss_rows])),
            mean_initial_total_loss=float(np.mean([r['total_loss'] for r in loss_rows]))),
        validation_predictions_computed=False,held_out_media_accessed=False,trained_checkpoint=None)
    write_json(out/'diagnostics.json',report)
    write_json(out/'configuration.json',dict(**config,diagnostic='forward_backward_no_optimizer',
        actual_epochs=0,actual_optimizer_steps=0,device='cpu',torch_version=torch.__version__,
        numpy_version=np.__version__,deterministic_algorithms=True,
        script_sha256=digest(__file__),bundle_lock_sha256=digest(path(args.bundle)/'lock.json')))
    plt.figure(figsize=(11,5))
    plt.bar(range(6),[r['heatmap_loss'] for r in loss_rows],color='#357ca5')
    plt.xticks(range(6),[r['recording_id']+'\nf'+str(r['frame_index']) for r in training],fontsize=8)
    plt.ylabel('Masked heatmap cross-entropy')
    plt.title('Initialization losses by image - same unchanged weights, NOT a learning curve')
    plt.tight_layout();plt.savefig(out/'initialization_losses.png',dpi=170);plt.close()
    thumbs=[]
    for row in training:
        with Image.open(out/'overlays'/f"{row['image_id']}.png") as original:
            tile=original.copy();tile.thumbnail((800,530));thumbs.append(tile)
    sheet=Image.new('RGB',(1600,3*560),'#16232e')
    for i,tile in enumerate(thumbs):sheet.paste(tile,((i%2)*800,(i//2)*560))
    sheet.save(out/'initialization_contact_sheet.jpg',quality=93)
    make_report(out,report,records)
    assert all(digest(p)==h for p,h in hashes.items())
    assert not list(out.rglob('*.pt'))
    check_bundle(args.bundle)
    write_json(out/'final_checks.json',dict(protected_inputs_unchanged=len(hashes),held_out_media_accessed=False,
        optimizer_steps=0,trained_checkpoints=0,bundle_integrity='PASS'))
    print(json.dumps({k:report[k] for k in ('status','initialization_metrics','target_decode_oracle_metrics','mechanics')},indent=2))


if __name__=='__main__':
    main()
