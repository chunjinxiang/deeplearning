"""Run official KaliCalib code locally; report every fallback explicitly.

Use the isolated runtime in outputs/.../research_registration_baseline_20261109.
No training, threshold tuning, source-label edits, or stock/held-out CourtVision inputs.
"""
from pathlib import Path
import contextlib
import importlib.metadata
import io
import json
import sys
import time
import zipfile
import cv2
import numpy as np
import torch
import matplotlib
from cycler import cycler

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.court_registration_v2.research_registration_common import *

# Compatibility only: deepsport-utilities expects hex strings, not newer matplotlib colors.
matplotlib.rcParams['axes.prop_cycle']=cycler(color=['#1f77b4','#ff7f0e','#2ca02c'])
sys.path.insert(0,str(OFFICIAL))
from kalicalib.model_resnet import makeModel
from kalicalib.estimateHomography import estimateCalibHM,getFieldPoints2d,checkProjection
from data.datasets.viewds import getFieldPoints
from modeling.example_camera_model import compute_camera_model,MEAN_H
from deepsport_utilities.calib import Calib


def decode_map(out,field):
    winning=(out==out.max(axis=0,keepdims=True))&(out>0)
    points=[]
    for i in range(93):
        yy,xx=np.where(winning[i])
        if not len(xx):continue
        points.append(dict(id=i,kind='court_plane' if i<91 else 'elevated_basket',
            xy_960=[float(xx.mean()*4),float(yy.mean()*4)],winning_pixels=len(xx),
            peak_score=float(out[i].max()),template_xyz=field[i].tolist()))
    return points


def normalize(H):
    return H/np.linalg.norm(H)


@torch.inference_mode()
def main():
    folder=OUT/'kalicalib';folder.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(4)
    inputs=[]
    with zipfile.ZipFile(OFFICIAL/'dataset/challenge_set.zip') as archive:
        for index in [0,1,2]:
            name=f'CHALLENGE/{index}.png';path=folder/'public_samples'/f'{index}.png';path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read(name))
            inputs.append(dict(id=f'public_challenge_{index}',image_path=str(path),gt=None,scope='official_public_sample',member=name))
    inputs += [dict(row,scope='permitted_court_A') for row in court_a()]
    write(folder/'input_manifest.json',[{k:v for k,v in r.items() if k!='document'} for r in inputs])
    field=getFieldPoints();rows=[];safety={};runtime={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','opencv-python','deepsport-utilities','calib3d','matplotlib','yacs','pytorch-ignite','mlworkflow']}
    runtime.update(python=sys.version,executable=sys.executable,cuda_available=torch.cuda.is_available(),
        environment='Separate venv, missing dependencies installed locally; existing project Torch/OpenCV reused read-only through explicit .pth bridge',
        compatibility='deepsport-utilities pinned 4.0.9 (5.2.1 removed Subset); hex matplotlib color cycle; official source unchanged; CPU and weights_only=True')
    write(folder/'runtime.json',runtime)
    for model_name in ['model_test','model_challenge']:
        checkpoint=OFFICIAL/'models'/f'{model_name}.pth';before=digest(checkpoint)
        unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)
        if unsafe:raise ValueError('Unexpected checkpoint globals: '+str(unsafe))
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert isinstance(state,dict) and all(torch.is_tensor(v) for v in state.values())
        model=makeModel().eval();loaded=model.load_state_dict(state,strict=True);model.requires_grad_(False)
        shapes={}
        hooks=[]
        for name in ['conv1','layer1','layer2','layer3','layer4','deconv1','deconv2','deconv3','deconv4']:
            hooks.append(getattr(model,name).register_forward_hook(lambda m,a,b,n=name: shapes.update({n:list(b.shape)})))
        for sample in inputs:
            print(model_name,sample['id'],flush=True);im=image(sample['image_path']);h,w=im.shape[:2]
            rgb=cv2.cvtColor(cv2.resize(im,(960,540)),cv2.COLOR_BGR2RGB)
            x=rgb.astype(np.float32)/255
            x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            start=time.perf_counter();heat=model(torch.from_numpy(x.transpose(2,0,1).copy())[None])
            seconds=time.perf_counter()-start
            assert list(heat.shape)==[1,94,135,240]
            points=decode_map(heat[0].numpy(),field);plane=[r for r in points if r['id']<91]
            src=np.float64([r['template_xyz'][:2] for r in plane]);dst=np.float64([r['xy_960'] for r in plane])
            H=None;inlier=np.zeros(len(plane),bool)
            cv2.setRNGSeed(4212)
            if len(src)>=4:
                H,mask=cv2.findHomography(src,dst,cv2.RANSAC,35,maxIters=2000)
                if mask is not None:inlier=mask.ravel().astype(bool)
            # Exactly the official evaluation image grid; only rescale to native AFTER calibration.
            cv2.setRNGSeed(4212);captured=io.StringIO()
            with contextlib.redirect_stdout(captured):
                calib=estimateCalibHM(heat,cv2.resize(im,(960,540)).copy(),getFieldPoints2d(),field,540,960,False)
            default=Calib.from_P(np.array(MEAN_H),width=960,height=540)
            fallback=bool(np.allclose(normalize(calib.P),normalize(default.P),atol=1e-6))
            # Independently reconstruct the official algorithm to detect axis/transposition mistakes.
            reconstructed=default
            if H is not None:
                with contextlib.redirect_stdout(captured):
                    check=compute_camera_model(dst[inlier].tolist(),np.c_[src[inlier],np.zeros(inlier.sum())].tolist(),(540,960))
                    if checkProjection(check,960,540):reconstructed=check
            discrepancy=float(np.max(abs(normalize(calib.P)-normalize(reconstructed.P))))
            assert discrepancy<1e-6,'Centroid/RANSAC/camera reproduction differs from official function'
            native_scale=np.diag([w/960,h/540,1.]);final=native_scale@calib.P[:,[0,1,3]]
            raw=None if H is None else native_scale@H
            pred=project(KALI_PAINT,final) if not fallback else None
            # Geometric diagnostics are not a substitute for independently reviewed landmark accuracy.
            geometrically_valid,geometry_reason=polygon_valid(final,np.float64([[0,505],[580,505],[580,995],[0,995]]))
            score=None if sample['gt'] is None or pred is None else metrics(pred,sample['gt'],im.shape)
            raw_score=None if sample['gt'] is None or raw is None else metrics(project(KALI_PAINT,raw),sample['gt'],im.shape)
            for point in points:
                point['native_xy']=(np.array(point['xy_960'])*[w/960,h/540]).tolist()
                point['ransac_inlier']=bool(inlier[[p['id'] for p in plane].index(point['id'])]) if point['id']<91 else None
            result=dict(model=model_name,image_id=sample['id'],scope=sample['scope'],image_shape=[w,h],
                inference_seconds=seconds,keypoints=points,plane_points=len(plane),ransac_inliers=int(inlier.sum()),
                fit_mean_residual_input_px=float(np.linalg.norm(project(src[inlier],H)-dst[inlier],axis=1).mean()) if H is not None and inlier.any() else None,
                raw_ransac_H_template_cm_to_native=None if raw is None else raw.tolist(),
                official_final_H_template_cm_to_native=final.tolist(),official_P_input_grid=calib.P.tolist(),
                author_mean_fallback=fallback,accepted_automatic_estimate=not fallback and geometrically_valid,
                geometry_reason=geometry_reason,independent_paint_metrics=score,raw_homography_paint_metrics=raw_score,
                paint_predictions=None if pred is None else pred.tolist(),official_equivalence_max_difference=discrepancy,
                official_messages=captured.getvalue(),physical_orientation='fixed end_0=x0, side_0=y995; not reselected by GT. Absolute venue orientation may be ambiguous to a symmetric court model.',
                metric_geometry_status='FIBA template hypothesis only; Court A dimensions unverified')
            rows.append(result)
            curves=[project(p,final) for p in template_curves()] if not fallback else []
            overlay(im,pred,[] if sample['gt'] is None else sample['gt'],f'{model_name} | {sample["id"]} | '+('ABSTAIN: author mean fallback' if fallback else 'candidate FIBA projection'),folder/f'{model_name}_{sample["id"]}_overlay.jpg',curves)
            point_im=im.copy()
            for p in points:
                x0,y0=np.rint(p['native_xy']).astype(int);color=(60,220,60) if p['ransac_inlier'] else (30,130,255)
                cv2.circle(point_im,(x0,y0),max(3,w//400),color,2)
                cv2.putText(point_im,str(p['id']),(x0+5,y0-5),cv2.FONT_HERSHEY_SIMPLEX,max(.4,w/2500),color,1,cv2.LINE_AA)
            save_image(folder/f'{model_name}_{sample["id"]}_keypoints.jpg',point_im)
            write(folder/'results.json',rows)
        for hook in hooks:hook.remove()
        safety[model_name]=dict(sha256=before,sha256_unchanged=digest(checkpoint)==before,unsafe_globals=unsafe,
            strict_load=True,parameters=sum(p.numel() for p in model.parameters()),shapes=shapes)
        write(folder/'checkpoint_compatibility.json',safety)
    write(folder/'execution.json',dict(model_forwards=len(rows),optimizer_steps=0,original_source_unchanged=True,
        published_metrics_reproduced=False,public_sample_count=3,
        blocker='Bundled challenge images have no public GT calibration in this archive. Test/val GT JSONs belong to different dataset keys; never paired with challenge frames. Full labeled benchmark not downloaded/preprocessed.'))
    print('Completed:',len(rows),'model/image pairs',flush=True)


if __name__=='__main__':main()
