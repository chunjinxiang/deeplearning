"""Visual/gradient QA on cleared training images only; zero optimizer steps."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from courtvision.court_registration_v2.core import write_json, digest
from courtvision.court_registration_v2.phase4 import check_bundle, output_directory
from courtvision.court_registration_v2.augmentation import AugmentedV2Dataset
from courtvision.court_registration_v2.learning import ROLES
from courtvision.landmark_cnn import to_canvas, masked_losses
from courtvision.landmark_transfer import ResNet18Heatmaps

COLORS = ['#00eaff', '#ffb83d', '#fe63ff', '#70ff70']


def clean(value):
    if isinstance(value, np.ndarray):return clean(value.tolist())
    if isinstance(value, dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):return [clean(v) for v in value]
    if isinstance(value, np.generic):return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):return None
    return value


def panel(image, xy, mask, title, details):
    canvas=Image.new('RGB',(500,510),'#14232c')
    canvas.paste(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),(58,62))
    d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    d.text((12,8),title,font=font,fill='white')
    d.text((12,32),details,font=small,fill='white')
    for i,(p,valid) in enumerate(zip(xy,mask)):
        if valid:
            x,y=p+np.array([58,62]);d.ellipse((x-4,y-4,x+4,y+4),outline=COLORS[i],width=2)
            d.text((x+6,y-14),str(i),font=font,fill=COLORS[i],stroke_width=1,stroke_fill='black')
    d.text((12,458),'0/1 = baseline side_0/1; 2/3 = free-throw side_0/1',font=small,fill='white')
    d.text((12,482),'Same semantic channels; temporary transformed targets only',font=small,fill='white')
    return canvas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();registry,records,config=check_bundle(args.bundle)
    out=output_directory(args.output)
    groups={g['court_group_id']:g for g in registry['groups']}
    rows=[r for r in records if r['split']=='train' and
          groups[r['court_group']].get('usage_status')=='cleared' and
          groups[r['court_group']].get('usage_evidence')]
    if not rows:raise ValueError('No usage-cleared training records available for real-image visual QA')
    dataset=AugmentedV2Dataset(rows,config['size'],augmentation=config['augmentation'],seed=config['seed'])
    if not dataset.augment:raise ValueError('Prepare a bundle with augmentation enabled')
    out.mkdir(parents=True);audit=[]
    sheet=Image.new('RGB',(1000,len(rows)*510),'#14232c')
    for i,row in enumerate(rows):
        dataset.set_epoch(0);raw=dataset.raw_samples[i];a=dataset.preview(i)
        before=panel(raw['image'],to_canvas(raw['xy'],raw['transform']),raw['coordinate_mask'],
                     row['image_id'],'BEFORE: deterministic letterbox')
        p=a['parameters'];after=panel(a['image'],a['xy_canvas'],a['coordinate_mask'],
              'AFTER: seed 42, epoch 0',f"scale {p['scale']:.3f}, dx {p['dx_fraction']:+.3f}, dy {p['dy_fraction']:+.3f}; cropped {int(a['cropped'].sum())}")
        pair=Image.new('RGB',(1000,510));pair.paste(before,(0,0));pair.paste(after,(500,0))
        pair.save(out/(row['image_id']+'.png'));sheet.paste(pair,(0,i*510))
        audit.append(dict(image_id=row['image_id'],original_native_xy=raw['xy'],
            transformed_native_xy=a['xy_native'],transformed_canvas_xy=a['xy_canvas'],
            canvas_affine=a['matrix'],parameters=p,coordinate_mask=a['coordinate_mask'],
            visibility_mask=a['visibility_mask'],visibility_target=a['visibility_target'],cropped=a['cropped']))
    sheet.save(out/'before_after.png')
    stats=dict(samples=0,original_visible=0,crop_masked=0,synthetic_negatives=0,nonfinite_targets=0)
    for epoch in range(32):
        dataset.set_epoch(epoch)
        for i,row in enumerate(rows):
            a=dataset.preview(i);raw=dataset.raw_samples[i]
            assert not a['coordinate_mask'][a['cropped']].any()
            assert not a['visibility_mask'][a['cropped']].any()
            assert np.array_equal(a['visibility_target'],raw['visibility_target'])
            assert np.isfinite(a['heatmaps']).all() and not a['heatmaps'][~a['coordinate_mask']].any()
            stats['samples']+=1;stats['original_visible']+=int(raw['coordinate_mask'].sum())
            stats['crop_masked']+=int(a['cropped'].sum())
    # Check the real augmented batch/loss/backward path, without an optimizer.
    dataset.set_epoch(0);torch.manual_seed(config['seed']);torch.set_num_threads(4)
    model=ResNet18Heatmaps(config['decoder_channels'],initialize_pretrained=True).train()
    batch={k:torch.stack([dataset[i][k] for i in range(min(2,len(dataset)))]) for k in dataset[0]}
    heat,vis=model(batch['image']);h,v=masked_losses(heat,vis,batch);loss=h+.1*v;loss.backward()
    gradients={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
    assert np.isfinite(list(gradients.values())).all() and sum(gradients.values())>0
    assert all(p.grad is None for p in model.backbone.parameters())
    write_json(out/'sample_audit.json',clean(audit))
    write_json(out/'checks.json',dict(status='PASS',samples=stats,heatmap_shape=list(heat.shape),
        total_loss=float(loss.detach()),heatmap_loss=float(h.detach()),visibility_loss=float(v.detach()),
        trainable_gradient_norms=gradients,backbone_gradients_absent=True,optimizer_steps=0,
        test_images_loaded=0,stock_images_loaded=0,source_images=[r['image_id'] for r in rows],
        bundle_lock_sha256=digest(Path(args.bundle)/'lock.json'),
        note='Preparation-only real augmented forward/backward; no optimizer or model checkpoint created'))
    print('PASS: visual and gradient checks; 0 optimizer steps; '+str(out))


if __name__=='__main__':main()
