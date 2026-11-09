"""Frozen automatic baselines on the same 151-frame permitted Court A segment."""
from pathlib import Path
import contextlib
import io
import sys
import time
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.court_registration_v2.run_kalicalib_reproduction import makeModel,estimateCalibHM,getFieldPoints2d,getFieldPoints,Calib,MEAN_H,normalize
from tools.court_registration_v2.research_registration_common import *
from courtvision.landmark_transfer import ResNet18Heatmaps
from courtvision.landmark_cnn import letterbox
from courtvision.court_registration_v2.learning import decode

RESNET={
    'resnet_ON':ROOT/'outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/best_diagnostic.pt',
    'resnet_OFF':ROOT/'outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation/best_diagnostic.pt'}


@torch.inference_mode()
def main():
    folder=OUT/'automatic_video';folder.mkdir(exist_ok=False)
    torch.set_num_threads(4);cv2.setNumThreads(4)
    models={};hashes={}
    for name in ['model_test','model_challenge']:
        path=OFFICIAL/'models'/f'{name}.pth';m=makeModel().eval();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        m.requires_grad_(False);models[name]=m;hashes[str(path)]=digest(path)
    for name,path in RESNET.items():
        saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['config']['model_ids']==NAMES
        m=ResNet18Heatmaps(16,initialize_pretrained=False).eval();m.load_state_dict(saved['model_state']);m.requires_grad_(False)
        models[name]=m;hashes[str(path)]=digest(path)
    annotations={r['document']['image']['frame_index']:r for r in court_a() if r['document']['image']['recording_id']=='IMG_3110.MOV'}
    capture=cv2.VideoCapture(str(ROOT/'data/videos/IMG_3110.MOV'));records=[];default=Calib.from_P(np.array(MEAN_H),width=960,height=540)
    field=getFieldPoints();start=time.perf_counter()
    try:
        for index in range(151):
            ok,im=capture.read()
            if not ok:raise ValueError('Video stopped at '+str(index))
            h,w=im.shape[:2]
            if index==0:assert np.array_equal(im,image(annotations[0]['image_path']))
            rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
            kali=cv2.resize(rgb,(960,540)).astype(np.float32)/255
            kali=(kali-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            kt=torch.from_numpy(kali.transpose(2,0,1).copy())[None]
            boxed,tr=letterbox(rgb,384)
            normalized=boxed.astype(np.float32)/255
            normalized=(normalized-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            rt=torch.from_numpy(normalized.transpose(2,0,1).copy())[None]
            for name,model in models.items():
                fallback=False;H=None;message='';score=None
                if name.startswith('model_'):
                    heat=model(kt);cv2.setRNGSeed(4212);captured=io.StringIO()
                    with contextlib.redirect_stdout(captured):
                        calib=estimateCalibHM(heat,cv2.resize(im,(960,540)).copy(),getFieldPoints2d(),field,540,960,False)
                    fallback=bool(np.allclose(normalize(calib.P),normalize(default.P),atol=1e-6));message=captured.getvalue()
                    if not fallback:H=np.diag([w/960,h/540,1.])@calib.P[:,[0,1,3]]
                    pred=None if fallback else project(KALI_PAINT,H)
                else:
                    heat,_=model(rt);pred,peaks=decode(heat[0],tr)
                    H=cv2.getPerspectiveTransform(LOCAL.astype(np.float32),pred.astype(np.float32))
                valid=False if H is None else polygon_valid(H,(KALI_PAINT if name.startswith('model_') else LOCAL)[[0,2,3,1]])[0]
                if index in annotations and pred is not None:
                    score=metrics(pred,annotations[index]['gt'],im.shape)
                    overlay(im,pred,annotations[index]['gt'],f'{name} | frame {index} | '+('training-view descriptive check' if name.startswith('resnet') else 'independent landmarks'),folder/f'{name}_f{index:03d}.jpg',[])
                records.append(dict(frame=index,model=name,author_fallback=fallback,geometry_valid=valid,
                    predictions=None if pred is None else pred.tolist(),metrics=score,official_messages=message))
            if index%30==0:
                print('Automatic comparison frame',index,'/150',flush=True);write(folder/'records.json',records)
    finally:capture.release()
    summary={}
    for name in models:
        rows=[r for r in records if r['model']==name]
        steps=[];accels=[]
        for a,b in zip(rows[:-1],rows[1:]):
            if a['predictions'] is not None and b['predictions'] is not None:
                steps.extend(np.linalg.norm(np.asarray(a['predictions'])-b['predictions'],axis=1).tolist())
        for a,b,c in zip(rows[:-2],rows[1:-1],rows[2:]):
            if all(r['predictions'] is not None for r in [a,b,c]):
                accels.extend(np.linalg.norm(np.asarray(c['predictions'])-2*np.asarray(b['predictions'])+a['predictions'],axis=1).tolist())
        summary[name]=dict(frames=len(rows),fallback_frames=sum(r['author_fallback'] for r in rows),geometrically_valid_frames=sum(r['geometry_valid'] for r in rows),
            estimated_corner_step_median_px=float(np.median(steps)) if steps else None,
            estimated_corner_step_p95_px=float(np.percentile(steps,95)) if steps else None,
            estimated_corner_second_difference_median_px=float(np.median(accels)) if accels else None,
            annotated_frame_metrics=[r for r in rows if r['frame'] in [0,60,150]])
    write(folder/'records.json',records);write(folder/'summary.json',summary)
    write(folder/'execution.json',dict(frames=151,model_forwards=604,optimizer_steps=0,seconds=time.perf_counter()-start,
        hashes_unchanged=all(digest(p)==v for p,v in hashes.items()),input='IMG_3110.MOV frames 0..150',
        caveat='ResNet training included annotations at frames 0,60,150: metrics are not independent generalization. Temporal jitter is estimate variation, not camera GT. No author mean fallback counted as registration.'))


if __name__=='__main__':main()
