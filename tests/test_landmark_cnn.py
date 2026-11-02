"""Coordinate, masking, metric and checkpoint contracts for the isolated CNN."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from courtvision.landmark_annotations import (Dataset,default_schema,digest_file,empty_annotation,training_targets)
from courtvision.landmark_cnn import (IDS,LandmarkDataset,LandmarkPredictor,LandmarkUNet,
    decode_predictions,from_canvas,gaussian_targets,letterbox,masked_losses,to_canvas)
from tools.train_court_landmarks import aggregate_metrics,prediction_rows,mean_position_prior


class LandmarkCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_letterbox_roundtrip_landscape_portrait_and_rounding(self):
        for width,height in ((3840,2160),(640,640),(777,431),(311,907)):
            with self.subTest(width=width,height=height):
                im = np.zeros((height,width,3),np.uint8)
                canvas, transform = letterbox(im,192)
                xy = np.array([[0,0],[width-1,height-1],[width*.37,height*.63]],np.float32)
                self.assertEqual(canvas.shape,(192,192,3))
                np.testing.assert_allclose(from_canvas(to_canvas(xy,transform),transform),xy,atol=.001)
                self.assertLessEqual(abs(transform['scale_x']-transform['scale_y']),1/min(width,height))

    def test_gaussians_only_exist_for_observed_points(self):
        xy = np.array([[60.,90.],[np.nan,np.nan],[0.,0.],[120.,40.]])
        heatmaps = gaussian_targets(xy,[True,False,False,True],192,96)
        np.testing.assert_allclose(heatmaps.sum((1,2)),[1,0,0,1],atol=1e-6)
        self.assertTrue(np.isfinite(heatmaps).all())
        y,x = np.unravel_index(heatmaps[0].argmax(),heatmaps[0].shape)
        self.assertLess(abs(x-((60+.5)/2-.5)),1)
        self.assertLess(abs(y-((90+.5)/2-.5)),1)

    def batch(self):
        return dict(heatmaps=torch.zeros(1,4,8,8),coordinate_mask=torch.tensor([[True,False,False,False]]),
            visibility_target=torch.tensor([[1.,0.,0.,0.]]),visibility_mask=torch.tensor([[True,True,False,False]]))

    def test_hidden_and_uncertain_channels_have_zero_coordinate_gradients(self):
        batch = self.batch()
        batch['heatmaps'][0,0,3,4] = 1.
        heat = torch.randn(1,4,8,8,requires_grad=True)
        vis = torch.zeros(1,4,requires_grad=True)
        a,b = masked_losses(heat,vis,batch,10.)
        (a+b).backward()
        self.assertGreater(float(heat.grad[0,0].abs().sum()),0)
        self.assertEqual(float(heat.grad[0,1:].abs().sum()),0)
        self.assertGreater(float(vis.grad[0,1]),0)  # known hidden pushes logit down
        self.assertEqual(float(vis.grad[0,2:].abs().sum()),0)

    def test_all_masked_batch_has_finite_zero_losses_and_gradients(self):
        batch = self.batch()
        batch['coordinate_mask'][:] = False
        batch['visibility_mask'][:] = False
        heat = torch.randn(1,4,8,8,requires_grad=True)
        vis = torch.randn(1,4,requires_grad=True)
        a,b = masked_losses(heat,vis,batch)
        self.assertEqual(float((a+b).detach()),0)
        (a+b).backward()
        self.assertEqual(float(heat.grad.abs().sum()+vis.grad.abs().sum()),0)

    def test_visibility_only_batch_has_no_coordinate_loss(self):
        batch = self.batch()
        batch['coordinate_mask'][:] = False
        batch['visibility_mask'][:] = True
        batch['visibility_target'][:] = 0
        a,b = masked_losses(torch.zeros(1,4,8,8),torch.zeros(1,4),batch)
        self.assertEqual(float(a),0)
        self.assertAlmostEqual(float(b),np.log(2),places=6)

    def test_decode_restores_native_pixels_and_does_not_clamp_padding_predictions(self):
        _, transform = letterbox(np.zeros((100,200,3),np.uint8),64)
        logits = torch.full((1,4,32,32),-100.)
        logits[:,:,15,20] = 100.
        predicted = decode_predictions(logits,torch.ones(1,4),[transform])[0]
        expected = from_canvas([40.5,30.5],transform)
        np.testing.assert_allclose(predicted['A']['candidate_xy'],expected,atol=1e-5)
        logits[:] = -100.
        logits[:,:,0,0] = 100.
        p = decode_predictions(logits,torch.ones(1,4),[transform])[0]['A']
        self.assertLess(p['candidate_xy'][1],0)
        self.assertFalse(p['in_image'])
        self.assertFalse(p['visible'])
        self.assertIsNone(p['xy'])

    def test_unet_has_four_heatmaps_and_four_visibility_logits(self):
        model = LandmarkUNet(base_channels=4)
        h,v = model(torch.zeros(2,3,64,64))
        self.assertEqual(h.shape,(2,4,32,32))
        self.assertEqual(v.shape,(2,4))
        (h.sum()+v.sum()).backward()
        self.assertIsNotNone(model.heatmap_head.weight.grad)

    def test_saved_checkpoint_predictor_reloads_without_training(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'checkpoint.pt'
            model = LandmarkUNet(4)
            torch.save(dict(model_state=model.state_dict(),schema=default_schema(),
                config=dict(base_channels=4,input_size=64,visibility_threshold=.5)),path)
            predictor = LandmarkPredictor(path,'cpu')
            points = predictor(np.zeros((80,160,3),np.uint8))
            self.assertEqual(tuple(points),IDS)
            self.assertTrue(all(np.isfinite(p['candidate_xy']).all() for p in points.values()))

    def test_dataset_keeps_hidden_and_uncertain_coordinates_out_of_targets(self):
        with TemporaryDirectory() as temporary:
            dataset = Dataset(Path(temporary)/'labels')
            entry = dataset.add_image(np.zeros((80,160,3),np.uint8),dict(kind='fixture'),'fixture_court')
            doc = empty_annotation(entry,dataset.schema)
            doc['review_status'] = 'reviewed'
            for row,state,xy in zip(doc['landmarks'],['visible','not_visible','uncertain','visible'],
                    [[20.,30.],None,[60.,45.],[100.,40.]]):
                row.update(state=state,xy=xy)
            dataset.save(entry,doc,expected_token=None)
            label = dataset.paths(entry)[0]
            record = dict(image_id=entry['image_id'],image_path=str(dataset.image_path(entry)),
                label_path=str(label),image_sha256=entry['sha256'],label_sha256=digest_file(label),
                width=160,height=80,targets=training_targets(doc))
            snapshot = deepcopy(record)
            training = LandmarkDataset([record],size=64,augment=True)
            example = training[0]
            self.assertEqual(record,snapshot)
            self.assertTrue(np.isnan(training.samples[0]['xy'][1:3]).all())
            self.assertEqual(example['coordinate_mask'].tolist(),[True,False,False,True])
            self.assertEqual(example['visibility_mask'].tolist(),[True,True,False,True])
            self.assertEqual(float(example['heatmaps'][1:3].sum()),0)
            self.assertEqual(digest_file(label),record['label_sha256'])

    def fixture_predictions(self):
        sample = dict(xy=np.array([[30.,40.],[np.nan,np.nan],[np.nan,np.nan],[np.nan,np.nan]]),
            coordinate_mask=[True,False,False,False],visibility_mask=[True,True,False,False],visibility_target=[1,0,0,0])
        dataset = SimpleNamespace(records=[dict(image_id='x',width=300,height=400,source_kind='fixture')],samples=[sample])
        points = {n:dict(candidate_xy=[60.,80.],visible=False,in_image=True,visibility_probability=.1) for n in IDS}
        return dataset,[points]

    def test_abstained_gt_visible_prediction_still_counts_as_coordinate_error(self):
        data,predictions = self.fixture_predictions()
        metrics = aggregate_metrics(prediction_rows(data,predictions,.5))
        self.assertEqual(metrics['coordinates']['points'],1)
        self.assertAlmostEqual(metrics['coordinates']['mean_error_px'],50.)
        self.assertAlmostEqual(metrics['coordinates']['nme_diagonal'],.1)
        self.assertEqual(metrics['coordinates']['visible_and_pck_005'],0)
        self.assertEqual(metrics['visibility_head']['fn'],1)
        self.assertEqual(metrics['visibility_head']['tn'],1)
        self.assertEqual(metrics['visibility_head']['known'],2)

    def test_no_negative_visibility_examples_yields_undefined_specificity(self):
        data,predictions = self.fixture_predictions()
        data.samples[0]['visibility_mask'] = [True,False,False,False]
        metrics = aggregate_metrics(prediction_rows(data,predictions,.5))
        self.assertIsNone(metrics['visibility_head']['specificity'])


if __name__=='__main__':
    unittest.main()
