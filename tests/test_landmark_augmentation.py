"""Geometry, crop-mask and V1 compatibility contracts for V2 augmentation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest

import cv2
import numpy as np
import torch

from courtvision.landmark_annotations import Dataset, digest_file, empty_annotation, training_targets
from courtvision.landmark_cnn import LandmarkDataset, gaussian_targets, letterbox, masked_losses, to_canvas
from courtvision.landmark_augmentation import AugmentedLandmarkDataset, geometric_sample, validate_geometry

GEOMETRY = dict(translation_fraction=.05,scale_min=.9,scale_max=1.1)


class LandmarkAugmentationTests(unittest.TestCase):
    def sample(self):
        image = np.zeros((100,200,3),np.uint8)
        cv2.circle(image,(50,20),4,(0,255,0),-1)
        canvas,t = letterbox(image,192)
        xy = np.array([[50,20],[np.nan,np.nan],[np.nan,np.nan],[198,98]],np.float32)
        mask = np.array([True,False,False,True])
        return dict(image=canvas,transform=t,xy=xy,coordinate_mask=mask,
            visibility_mask=np.array([True,True,False,True]),visibility_target=np.array([1,0,0,1],np.float32),
            heatmaps=gaussian_targets(to_canvas(xy,t),mask,192,96))

    def record(self, directory, split='train'):
        dataset = Dataset(Path(directory)/'data')
        entry = dataset.add_image(np.full((100,200,3),90,np.uint8),dict(kind='fixture'),'fixture')
        doc = empty_annotation(entry,dataset.schema)
        doc['review_status'] = 'reviewed'
        for point,xy in zip(doc['landmarks'],([40,20],[160,20],[160,80],[40,80])):
            point.update(state='visible',xy=xy)
        dataset.save(entry,doc,expected_token=None)
        label = dataset.paths(entry)[0]
        return dict(split=split,image_id=entry['image_id'],image_path=str(dataset.image_path(entry)),
            label_path=str(label),image_sha256=entry['sha256'],label_sha256=digest_file(label),
            width=200,height=100,targets=training_targets(doc))

    def test_affine_image_marker_and_coordinates_agree(self):
        sample = self.sample()
        result = geometric_sample(sample,.93,.04,.03)
        center = np.array([99.5,49.5])
        expected = (sample['xy'][0]-center)*.93+center+[8,3]
        np.testing.assert_allclose(result['xy_native'][0],expected,atol=1e-5)
        im = result['image'].astype(float)
        weight = np.maximum(im[:,:,1]-im[:,:,0],0)
        yy,xx = np.mgrid[:192,:192]
        centroid = [(xx*weight).sum()/weight.sum(),(yy*weight).sum()/weight.sum()]
        np.testing.assert_allclose(centroid,result['xy_canvas'][0],atol=.1)
        y,x = np.unravel_index(result['heatmaps'][0].argmax(),(96,96))
        np.testing.assert_allclose([x,y],(result['xy_canvas'][0]+.5)/2-.5,atol=.51)

    def test_crop_masks_both_losses_without_creating_negative(self):
        result = geometric_sample(self.sample(),1,.05,.05)
        self.assertEqual(result['cropped'].tolist(),[False,False,False,True])
        self.assertEqual(result['coordinate_mask'].tolist(),[True,False,False,False])
        self.assertEqual(result['visibility_mask'].tolist(),[True,True,False,False])
        self.assertEqual(result['visibility_target'].tolist(),[1,0,0,1])
        np.testing.assert_allclose(result['heatmaps'].sum((1,2)),[1,0,0,0],atol=1e-6)
        batch = {k:torch.from_numpy(result[k]).unsqueeze(0) for k in
                 ('heatmaps','coordinate_mask','visibility_mask','visibility_target')}
        heat = torch.zeros(1,4,96,96,requires_grad=True)
        vis = torch.zeros(1,4,requires_grad=True)
        a,b = masked_losses(heat,vis,batch,10.)
        (a+b).backward()
        self.assertEqual(float(heat.grad[0,3].abs().sum()),0)
        self.assertEqual(float(vis.grad[0,3]),0)
        self.assertGreater(float(vis.grad[0,1]),0)  # genuine hidden point still learns negative
        self.assertEqual(float(vis.grad[0,2]),0)  # unknown remains unknown

    def test_geometry_preserves_cache_and_letterbox_padding(self):
        sample = self.sample()
        original = deepcopy(sample)
        result = geometric_sample(sample,1.1,-.05,.05)
        for key,value in original.items():
            if isinstance(value,np.ndarray):
                np.testing.assert_equal(sample[key],value)
            else:
                self.assertEqual(sample[key],value)
        self.assertTrue((result['image'][:48]==114).all())
        self.assertTrue((result['image'][144:]==114).all())
        self.assertTrue(np.isnan(result['xy_native'][1:3]).all())

    def test_all_cropped_visible_points_produce_finite_zero_loss(self):
        sample = self.sample()
        sample['xy'][:] = [198,98]
        sample['coordinate_mask'][:] = True
        sample['visibility_mask'][:] = True
        sample['visibility_target'][:] = 1
        result = geometric_sample(sample,1.1,.05,.05)
        batch = {k:torch.from_numpy(result[k]).unsqueeze(0) for k in
                 ('heatmaps','coordinate_mask','visibility_mask','visibility_target')}
        heat = torch.zeros(1,4,96,96,requires_grad=True)
        vis = torch.zeros(1,4,requires_grad=True)
        a,b = masked_losses(heat,vis,batch,10.)
        (a+b).backward()
        self.assertEqual(float((a+b).detach()),0)
        self.assertEqual(float(heat.grad.abs().sum()+vis.grad.abs().sum()),0)

    def test_validation_and_test_tensors_are_exactly_v1(self):
        with TemporaryDirectory() as directory:
            for split in ('validation','test'):
                row = self.record(Path(directory)/split,split)
                base = LandmarkDataset([row],192,False)
                variant = AugmentedLandmarkDataset([row],192,False,geometry=GEOMETRY,seed=5)
                for key in ('image','heatmaps','coordinate_mask','visibility_mask','visibility_target'):
                    self.assertTrue(torch.equal(base[0][key],variant[0][key]),key)
                variant.augment = True
                with self.assertRaises(ValueError):
                    variant[0]
                with self.assertRaises(ValueError):
                    AugmentedLandmarkDataset([row],192,True,geometry=GEOMETRY,seed=5)

    def test_identity_geometry_keeps_v1_photometric_behavior(self):
        with TemporaryDirectory() as directory:
            row = self.record(directory)
            base = LandmarkDataset([row],192,True)
            variant = AugmentedLandmarkDataset([row],192,True,
                geometry=dict(translation_fraction=0,scale_min=1,scale_max=1),seed=5)
            random.seed(13)
            original = base[0]
            random.seed(13)
            augmented = variant[0]
            for key in ('image','heatmaps','coordinate_mask','visibility_mask','visibility_target'):
                self.assertTrue(torch.equal(original[key],augmented[key]),key)

    def test_seeded_sequence_and_evaluation_do_not_mutate_supervision(self):
        with TemporaryDirectory() as directory:
            row = self.record(directory)
            first = AugmentedLandmarkDataset([row],192,True,geometry=GEOMETRY,seed=29)
            second = AugmentedLandmarkDataset([row],192,True,geometry=GEOMETRY,seed=29)
            for i in range(4):
                random.seed(i)
                a = first[0]
                random.seed(i)
                b = second[0]
                self.assertTrue(torch.equal(a['image'],b['image']))
                self.assertTrue(torch.equal(a['heatmaps'],b['heatmaps']))
            self.assertEqual(first.augmentation_stats['synthetic_negative_labels'],0)
            first.augment = False
            self.assertTrue(torch.equal(first[0]['image'],LandmarkDataset([row],192,False)[0]['image']))

    def test_no_flip_rotation_or_distortion_configuration(self):
        for bad in (dict(GEOMETRY,flip=True),dict(GEOMETRY,scale_min=.8),
                    dict(GEOMETRY,translation_fraction=.2)):
            with self.assertRaises(ValueError):
                validate_geometry(bad)
        with self.assertRaises(ValueError):
            geometric_sample(self.sample(),-1,0,0)


if __name__=='__main__':
    unittest.main()
