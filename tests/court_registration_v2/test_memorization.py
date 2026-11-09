"""Isolated diagnostic controls; no real images, official training or stock input."""
from copy import deepcopy
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from courtvision.court_registration_v2.memorization import (
    COURT_A,eligible_court_a,synthetic_scene,checkpoint_metadata)
from courtvision.landmark_cnn import letterbox,to_canvas,from_canvas,gaussian_targets,masked_losses
from courtvision.court_registration_v2.learning import decode


class MemorizationTests(unittest.TestCase):
    def test_unverified_usage_returns_before_annotations_or_images_open(self):
        r=dict(groups=[dict(court_group_id=COURT_A,split='train',identity_confirmed=True,
                           usage_status='unverified',usage_evidence=None)],images=[{'private':'must not read'}])
        with patch('courtvision.court_registration_v2.memorization.read_json',side_effect=AssertionError('Unexpected read')):
            rows,audit=eligible_court_a(r)
        self.assertEqual(rows,[])
        self.assertEqual(audit['eligible_images'],0)

    def test_clearance_without_evidence_or_nontraining_split_is_not_eligible(self):
        group=dict(court_group_id=COURT_A,split='train',identity_confirmed=True,usage_status='cleared',usage_evidence=None)
        for changes in ({},{'split':'validation','usage_evidence':'fixture'},{'identity_confirmed':False,'usage_evidence':'fixture'}):
            g=deepcopy(group);g.update(changes)
            self.assertEqual(eligible_court_a(dict(groups=[g],images=[]))[0],[])

    def test_unexpected_stock_recording_cannot_enter_court_a_path(self):
        r=dict(groups=[dict(court_group_id=COURT_A,split='train',identity_confirmed=True,
                           usage_status='cleared',usage_evidence='synthetic unit fixture')],
               images=[dict(court_id=COURT_A,recording_id='test5.mp4')])
        with self.assertRaisesRegex(ValueError,'Unexpected recording'):
            eligible_court_a(r)

    def test_generated_landscape_and_portrait_coordinate_integrity(self):
        for i in (0,1):
            image,xy,H=synthetic_scene(i)
            repeat,other,_=synthetic_scene(i)
            np.testing.assert_array_equal(image,repeat)
            np.testing.assert_array_equal(xy,other)
            _,tr=letterbox(image,384)
            self.assertTrue(tr['left']>0 or tr['top']>0)
            np.testing.assert_allclose(from_canvas(to_canvas(xy,tr),tr),xy,atol=.001)
            target=gaussian_targets(to_canvas(xy,tr),[True]*4,384,192)
            pred,_=decode(torch.log(torch.tensor(target).clamp_min(1e-30)),tr)
            self.assertTrue((np.linalg.norm(pred-xy,axis=1)<.01*np.hypot(image.shape[1],image.shape[0])).all())
        with self.assertRaises(ValueError):synthetic_scene(2)

    def test_metadata_roundtrip_is_safe_loadable(self):
        original=dict(nme=np.float64(.003),pck=np.bool_(True),count=np.int64(50),points=np.float32([1,2]))
        safe=checkpoint_metadata(original)
        checkpoint=io.BytesIO()
        torch.save(dict(model_state={'weight':torch.ones(2)},metrics=safe),checkpoint)
        checkpoint.seek(0)
        loaded=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.assertEqual(loaded['metrics'],safe)
        self.assertIsInstance(loaded['metrics']['nme'],float)

    def test_unknown_channels_receive_no_coordinate_or_visibility_gradient(self):
        logits=torch.zeros(1,4,12,12,requires_grad=True)
        visibility=torch.zeros(1,4,requires_grad=True)
        heat=torch.zeros_like(logits);heat[0,0,5,6]=1
        batch=dict(heatmaps=heat,coordinate_mask=torch.tensor([[1,0,0,0]]),
                   visibility_mask=torch.tensor([[1,0,0,0]]),visibility_target=torch.tensor([[1.,0.,0.,0.]]))
        a,b=masked_losses(logits,visibility,batch);(a+.1*b).backward()
        self.assertEqual(float(logits.grad[:,1:].abs().sum()),0.)
        self.assertEqual(float(visibility.grad[:,1:].abs().sum()),0.)


if __name__=='__main__':unittest.main()
