import unittest
from copy import deepcopy
import cv2
import numpy as np
import torch
from courtvision.court_registration_v2.core import empty_annotation,CONVENTION
from courtvision.court_registration_v2.learning import targets,readiness,image_metrics,ROLES
from courtvision.court_registration_v2.registration_assistance import register,propose
from courtvision.landmark_cnn import letterbox,to_canvas,from_canvas,gaussian_targets,masked_losses


class MultiCourtTests(unittest.TestCase):
    def doc(self):
        d=empty_annotation(dict(image_id='unit',path='not_used',sha256='unit',court_id='unit',recording_id='unit',
            width=400,height=240,source=dict(video_sha256='unit')))
        d.update(review_status='reviewed',reviewer='unit fixture',marking_convention=CONVENTION)
        d['orientation'].update(visible_end='end_0',confirmed=True,end_0_anchor='unit basket',side_0_anchor='unit wall')
        for i,role in enumerate(ROLES):d['features']['end_0.'+role]=dict(state='visible',pixels=[[[40,40],[180,40],[40,180],[180,180]][i]],confirmed=True,origin='unit')
        return d

    def test_visibility_masks_and_uncertain_exclusion(self):
        d=self.doc();d['features']['end_0.'+ROLES[0]]['state']='uncertain'
        d['features']['end_0.'+ROLES[1]].update(state='out_of_frame',pixels=[])
        d['features']['end_0.'+ROLES[2]].update(state='not_applicable',pixels=[],reason='fixture only')
        t=targets(d)
        self.assertEqual(t['coordinate_mask'],[False,False,False,True])
        self.assertEqual(t['visibility_mask'],[False,True,False,True])
        self.assertEqual(t['xy'][:3],[None,None,None])
        d['review_status']='draft';self.assertFalse(any(targets(d)['coordinate_mask']))

    def test_letterbox_and_masked_gradient(self):
        _,tr=letterbox(np.zeros((1056,1920,3),np.uint8),384)
        xy=np.float32([[0,0],[1919,1055],[500,500],[np.nan,np.nan]])
        np.testing.assert_allclose(from_canvas(to_canvas(xy,tr),tr)[:3],xy[:3],atol=.001)
        heat=gaussian_targets(to_canvas(xy,tr),[True,True,True,False],384,192)
        self.assertEqual(float(heat[3].sum()),0.)
        logits=torch.zeros(1,4,192,192,requires_grad=True);vis=torch.zeros(1,4,requires_grad=True)
        batch=dict(heatmaps=torch.tensor(heat)[None],coordinate_mask=torch.tensor([[1,1,1,0]]),
                   visibility_target=torch.tensor([[1.,1.,1.,0.]]),visibility_mask=torch.tensor([[1,1,1,0]]))
        a,b=masked_losses(logits,vis,batch);(a+b).backward()
        self.assertEqual(float(logits.grad[0,3].abs().sum()),0.);self.assertEqual(float(vis.grad[0,3]),0.)

    def test_registry_blocks_alias_leakage_and_unverified_usage(self):
        registry=dict(groups=[dict(court_group_id='one',split='train',physical_aliases=['same_venue'],identity_confirmed=True,usage_status='cleared',usage_evidence='unit'),
                              dict(court_group_id='two',split='validation',physical_aliases=['same_venue'],identity_confirmed=False,usage_status='unverified')])
        r=readiness(registry,[])
        self.assertFalse(r['can_train']);self.assertIn('Same physical alias crosses splits',r['blockers'])

    def test_partial_quad_abstention_not_counted_as_success(self):
        row=dict(image_id='unit',court_group='unit',width=400,height=240,targets=targets(self.doc()))
        points=np.array(row['targets']['xy'],float);points[2]=np.nan
        m=image_metrics(points,row);self.assertFalse(m['all_four_success_5pct'])
        self.assertTrue(m['errors'][ROLES[2]]['failure'])
        points=np.array(row['targets']['xy'],float);self.assertTrue(image_metrics(points,row)['all_four_success_5pct'])

    def test_registration_stationary_translation_and_blank_rejection(self):
        rng=np.random.default_rng(1);im=rng.integers(0,256,(240,400,3),dtype=np.uint8)
        same=register(im,im);self.assertTrue(same['accepted']);self.assertTrue(same['direct_reuse_allowed'])
        moved=cv2.warpAffine(im,np.float32([[1,0,12],[0,1,7]]),(400,240))
        r=register(im,moved);self.assertTrue(r['accepted']);self.assertFalse(r['direct_reuse_allowed'])
        self.assertFalse(register(np.zeros_like(im),np.zeros_like(im))['accepted'])

    def test_wrong_recording_and_unreviewed_seed_rejected(self):
        d=self.doc();entry=deepcopy(d['image']);entry['recording_id']='unrelated'
        im=np.zeros((240,400,3),np.uint8)
        with self.assertRaises(ValueError):propose(d,entry,im,im)
        d['review_status']='draft'
        with self.assertRaises(ValueError):propose(d,d['image'],im,im)


if __name__=='__main__':unittest.main()
