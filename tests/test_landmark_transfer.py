"""Transfer experiment contracts; no training release or original label edits."""
import unittest
import torch

from courtvision.landmark_transfer import (
    ResNet18Heatmaps, official_weights_path, state_fingerprint, imagenet_normalize,
)
from courtvision.landmark_cnn import masked_losses


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.official = torch.load(official_weights_path(),map_location='cpu',weights_only=True)

    def test_actual_imagenet_tensors_and_removed_classifier(self):
        model = ResNet18Heatmaps()
        self.assertTrue(torch.equal(model.backbone.conv1.weight,self.official['conv1.weight']))
        self.assertTrue(torch.equal(model.backbone.layer4[1].conv2.weight,self.official['layer4.1.conv2.weight']))
        self.assertIsInstance(model.backbone.fc,torch.nn.Identity)
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))

    def test_frozen_backbone_and_bn_stay_unchanged_after_decoder_update(self):
        model = ResNet18Heatmaps().train()
        initial = state_fingerprint(model.backbone)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
        heat,vis = model(torch.randn(2,3,64,64))
        self.assertEqual(heat.shape,(2,4,32,32))
        self.assertEqual(vis.shape,(2,4))
        (heat.square().mean()+vis.square().mean()).backward()
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        optimizer.step()
        self.assertEqual(initial,state_fingerprint(model.backbone))
        self.assertTrue(all(not m.training for m in model.backbone.modules() if isinstance(m,torch.nn.BatchNorm2d)))

    def test_finetuning_only_layer4_and_ignores_stale_cached_stage4(self):
        model = ResNet18Heatmaps().eval()
        with torch.no_grad():
            features = model.encode(torch.randn(2,3,64,64))
        model.set_stage('layer4')
        model.train()
        trainable = [n for n,p in model.backbone.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all(n.startswith('layer4.') for n in trainable))
        self.assertFalse(model.backbone.bn1.training)
        self.assertFalse(model.backbone.layer4[0].bn1.training)
        original = model(features)[0]
        corrupted = features[:-1]+[torch.zeros_like(features[-1])]
        self.assertTrue(torch.equal(original,model(corrupted)[0]))
        original.square().mean().backward()
        self.assertIsNotNone(model.backbone.layer4[1].conv2.weight.grad)
        self.assertIsNone(model.backbone.layer3[0].conv1.weight.grad)

    def test_cached_and_full_forward_agree(self):
        model = ResNet18Heatmaps().eval()
        image = torch.randn(2,3,64,64)
        with torch.no_grad():
            direct = model(image)
            cached = model(model.encode(image))
        for a,b in zip(direct,cached):
            self.assertTrue(torch.equal(a,b))

    def test_imagenet_normalization_preserves_tensor_geometry(self):
        rgb = torch.zeros(3,17,31)
        result = imagenet_normalize(rgb)
        self.assertEqual(result.shape,rgb.shape)
        expected = torch.tensor([(.5-.485)/.229,(.5-.456)/.224,(.5-.406)/.225])
        self.assertTrue(torch.allclose(result[:,0,0],expected))
        self.assertTrue(torch.equal(rgb,torch.zeros_like(rgb)))

    def test_hidden_and_uncertain_heatmap_gradients_are_masked(self):
        logits = torch.randn(1,4,8,8,requires_grad=True)
        vis = torch.randn(1,4,requires_grad=True)
        target = torch.ones_like(logits)/64
        sample = dict(heatmaps=target,coordinate_mask=torch.tensor([[True,False,False,True]]),
                      visibility_target=torch.tensor([[1.,0.,0.,1.]]),
                      visibility_mask=torch.tensor([[True,True,False,True]]))
        heat_loss,visibility_loss = masked_losses(logits,vis,sample,10.)
        (heat_loss+visibility_loss).backward()
        self.assertEqual(float(logits.grad[:,1:3].abs().sum()),0.)
        self.assertEqual(float(vis.grad[:,2].abs().sum()),0.)
        self.assertGreater(float(vis.grad[:,1].abs().sum()),0.)


if __name__=='__main__':
    unittest.main()
