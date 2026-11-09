"""Coordinate/masking/RNG and gated wiring tests; no model training."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from courtvision.court_registration_v2.augmentation import (
    DEFAULT, configuration, draw, augment_sample, AugmentedV2Dataset)
from courtvision.court_registration_v2.learning import V2Dataset, evaluate, targets, ROLES
from courtvision.court_registration_v2.core import empty_annotation, CONVENTION, write_json, digest, save_png
from courtvision.court_registration_v2.phase4 import run_training, validate_run
from courtvision.landmark_cnn import letterbox, to_canvas, gaussian_targets, masked_losses


class AugmentationTests(unittest.TestCase):
    def sample(self, width=1280, height=719, xy=None):
        native = np.zeros((height,width,3), np.uint8)
        xy = np.asarray(xy if xy is not None else [[300,250],[900,250],[300,550],[900,550]], np.float32)
        for p in xy[np.isfinite(xy).all(1)]:
            cv2.circle(native, tuple(np.rint(p).astype(int)), 10, (255,255,255), -1)
        canvas,tr = letterbox(native,384)
        mask = np.isfinite(xy).all(1)
        return dict(image=canvas,transform=tr,xy=xy,coordinate_mask=mask,
                    visibility_mask=mask.copy(),visibility_target=mask.astype(np.float32))

    def parameters(self, **kw):
        return dict(dict(scale=1.,dx_fraction=0.,dy_fraction=0.,brightness=1.,contrast=1.),**kw)

    def test_reproducible_independent_of_sample_order_and_global_rng(self):
        first = draw(DEFAULT,42,3,'image_a')
        np.random.seed(987);draw(DEFAULT,42,9,'image_b')
        self.assertEqual(first,draw(DEFAULT,42,3,'image_a'))
        self.assertNotEqual(first,draw(DEFAULT,43,3,'image_a'))
        self.assertNotEqual(first,draw(DEFAULT,42,4,'image_a'))
        self.assertNotEqual(first,draw(DEFAULT,42,3,'image_b'))

    def test_only_requested_ranges_and_transforms(self):
        self.assertFalse(configuration()['enabled'])
        for bad in [dict(horizontal_flip=True),dict(rotation=0),dict(translation_fraction=.04),
                    dict(scale_min=.90),dict(brightness_fraction=.2),dict(contrast_fraction=float('nan'))]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):configuration(bad)
        for epoch in range(100):
            p=draw(DEFAULT,42,epoch,'unit')
            self.assertLessEqual(abs(p['dx_fraction']),.03)
            self.assertLessEqual(abs(p['dy_fraction']),.03)
            self.assertTrue(.95<=p['scale']<=1.05)
            self.assertTrue(.92<=p['brightness']<=1.08 and .92<=p['contrast']<=1.08)

    def test_native_affine_conjugation_and_raster_alignment(self):
        for width,height in [(1280,719),(719,1280)]:
            xy=np.array([[.3*width,.3*height],[.7*width,.3*height],
                         [.3*width,.7*height],[.7*width,.7*height]],np.float32)
            sample=self.sample(width,height,xy)
            p=self.parameters(scale=1.05,dx_fraction=.03,dy_fraction=-.03)
            a=augment_sample(sample,p)
            wh=np.array([width,height]);expected=(xy-(wh-1)/2)*1.05+(wh-1)/2+wh*[.03,-.03]
            np.testing.assert_allclose(a['xy_native'],expected,atol=.0002)
            canvas=to_canvas(xy,sample['transform'])
            affine=np.c_[canvas,np.ones(4)]@a['matrix'].T
            np.testing.assert_allclose(a['xy_canvas'],affine,atol=.0001)
            self.assertEqual(a['matrix'][0,1],0);self.assertEqual(a['matrix'][1,0],0)
            # Real raster marker centers agree with the transformed label positions.
            for x,y in a['xy_canvas']:
                ix,iy=int(round(float(x))),int(round(float(y)))
                crop=a['image'][iy-6:iy+7,ix-6:ix+7,0].astype(float)
                yy,xx=np.mgrid[iy-6:iy+7,ix-6:ix+7]
                centroid=np.array([(xx*crop).sum(),(yy*crop).sum()])/crop.sum()
                self.assertLess(np.linalg.norm(centroid-[x,y]),.6)

    def test_crop_masks_both_losses_without_negative_label(self):
        s=self.sample(xy=[[1,300],[900,300],[np.nan,np.nan],[np.nan,np.nan]])
        s['visibility_mask'][3]=True  # genuine pre-existing not-visible example
        a=augment_sample(s,self.parameters(dx_fraction=-.03))
        self.assertEqual(a['coordinate_mask'].tolist(),[False,True,False,False])
        self.assertEqual(a['visibility_mask'].tolist(),[False,True,False,True])
        self.assertEqual(a['visibility_target'].tolist(),[1,1,0,0])
        self.assertTrue(np.isnan(a['xy_native'][2:]).all())
        self.assertEqual(float(a['heatmaps'][[0,2,3]].sum()),0)
        batch={k:torch.from_numpy(a[k])[None] for k in ('heatmaps','coordinate_mask','visibility_mask','visibility_target')}
        logits=torch.zeros_like(batch['heatmaps'],requires_grad=True)
        vis=torch.zeros(1,4,requires_grad=True)
        h,v=masked_losses(logits,vis,batch);(h+.1*v).backward()
        self.assertEqual(float(logits.grad[0,0].abs().sum()),0)
        self.assertEqual(float(vis.grad[0,0]),0)
        self.assertEqual(float(vis.grad[0,2]),0)
        self.assertGreater(float(vis.grad[0,3]),0)

    def test_heatmaps_regenerated_semantics_and_input_unchanged(self):
        s=self.sample();before=deepcopy(s)
        a=augment_sample(s,self.parameters(scale=.95,dx_fraction=.03))
        expected=gaussian_targets(a['xy_canvas'],a['coordinate_mask'],384,192)
        np.testing.assert_array_equal(a['heatmaps'],expected)
        for i in range(4):
            y,x=np.unravel_index(a['heatmaps'][i].argmax(),(192,192))
            self.assertLess(np.linalg.norm([x,y] - ((a['xy_canvas'][i]+.5)/2-.5)),.71)
        for key in ('image','xy','coordinate_mask','visibility_mask','visibility_target'):
            np.testing.assert_array_equal(s[key],before[key])

    def test_photometric_only_preserves_geometry_and_padding(self):
        s=self.sample();a=augment_sample(s,self.parameters(brightness=.92,contrast=1.08))
        np.testing.assert_array_equal(a['xy_native'],s['xy'])
        self.assertFalse(np.array_equal(a['image'],s['image']))
        top=s['transform']['top'];self.assertTrue((a['image'][:top]==114).all())
        np.testing.assert_array_equal(a['coordinate_mask'],s['coordinate_mask'])

    def fixture(self, folder):
        image=folder/'image.png';label=folder/'label.json'
        save_png(image,np.full((160,256,3),170,np.uint8))
        doc=empty_annotation(dict(image_id='unit',path=str(image),sha256=digest(image),
             court_id='unit_court',recording_id='unit',width=256,height=160))
        doc.update(review_status='reviewed',reviewer='unit',marking_convention=CONVENTION)
        doc['orientation'].update(visible_end='end_0',confirmed=True,end_0_anchor='unit basket',side_0_anchor='unit wall')
        for role,xy in zip(ROLES,[[40,40],[180,40],[40,120],[180,120]]):
            doc['features']['end_0.'+role].update(state='visible',pixels=[xy],confirmed=True)
        write_json(label,doc)
        return dict(image_id='unit',image_path=str(image),annotation_path=str(label),image_sha256=digest(image),
                    annotation_sha256=digest(label),width=256,height=160,targets=targets(doc),split='train')

    def test_disabled_exactly_matches_existing_dataset_and_memorization_default(self):
        with TemporaryDirectory() as d:
            row=self.fixture(Path(d));old=V2Dataset([row],64);new=AugmentedV2Dataset([row],64)
            for k in old[0]:self.assertTrue(torch.equal(old[0][k],new[0][k]),k)
            row['split']='validation';plain=AugmentedV2Dataset([row],64,augmentation={'enabled':False})
            self.assertFalse(plain.augment)
            for k in old[0]:self.assertTrue(torch.equal(old[0][k],plain[0][k]),k)

    def test_validation_and_test_rejected_before_images_loaded(self):
        for split in ('validation','test','quarantine'):
            with self.assertRaisesRegex(ValueError,'training records only'):
                AugmentedV2Dataset([dict(split=split)],augmentation=DEFAULT)

    def test_epoch_changes_training_sample_and_evaluation_rejects_augmentation(self):
        with TemporaryDirectory() as d:
            row=self.fixture(Path(d));dataset=AugmentedV2Dataset([row],64,augmentation=DEFAULT)
            first=dataset[0];again=dataset[0]
            for k in first:self.assertTrue(torch.equal(first[k],again[k]))
            dataset.set_epoch(1)
            self.assertFalse(torch.equal(first['heatmaps'],dataset[0]['heatmaps']))
            with self.assertRaisesRegex(ValueError,'deterministic, unaugmented'):
                evaluate(None,dataset,'cpu')

    def test_official_training_and_validation_remain_blocked(self):
        registry=dict(groups=[])
        for action,args in [(run_training,('none','outputs/unused')),
                            (validate_run,('none','none','outputs/unused'))]:
            with patch('courtvision.court_registration_v2.phase4.check_bundle',return_value=(registry,[],{})), \
                 patch('courtvision.court_registration_v2.phase4.train') as fit:
                with self.assertRaisesRegex(ValueError,'NOT STARTED'):action(*args)
                fit.assert_not_called()

    def test_prepared_config_reaches_training(self):
        class Captured(Exception):pass
        config=dict(seed=42,epochs=40,patience=8,size=384,augmentation=dict(DEFAULT))
        with patch('courtvision.court_registration_v2.phase4.check_bundle',return_value=({},[],config)), \
             patch('courtvision.court_registration_v2.phase4.readiness',return_value={'can_train':True}), \
             patch('courtvision.court_registration_v2.phase4.output_directory',return_value=Path('unused')), \
             patch('courtvision.court_registration_v2.phase4.train',side_effect=Captured) as fit:
            with self.assertRaises(Captured):run_training('unit','unit')
            self.assertEqual(fit.call_args.kwargs['augmentation'],DEFAULT)


if __name__ == '__main__':unittest.main()
