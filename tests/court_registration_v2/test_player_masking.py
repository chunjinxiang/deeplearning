"""Mask controls must preserve area, source pixels and landmark neighborhoods."""
import unittest
import numpy as np

from tools.court_registration_v2.run_player_masking_sensitivity import translate_mask, validate_mask, apply_fill


class PlayerMaskingTests(unittest.TestCase):
    def test_translation_preserves_exact_shape_and_area(self):
        mask=np.zeros((80,100),bool);mask[10:20,10:13]=True;mask[20:24,12:20]=True
        moved=translate_mask(mask,40,30)
        np.testing.assert_array_equal(translate_mask(moved,-40,-30),mask)
        self.assertEqual(mask.sum(),moved.sum())
        validate_mask(moved,mask,np.zeros_like(mask),control=True)

    def test_clipped_control_is_rejected(self):
        mask=np.zeros((30,30),bool);mask[4:8,5:10]=True
        with self.assertRaisesRegex(ValueError,'clipped'):translate_mask(mask,-6,0)

    def test_control_guard_player_and_area_checks(self):
        player=np.zeros((100,100),bool);player[20:25,20:25]=True
        guard=np.zeros_like(player);guard[70,70]=True
        candidate=translate_mask(player,50,50)
        with self.assertRaisesRegex(ValueError,'protected'):validate_mask(candidate,player,guard,control=True)
        with self.assertRaisesRegex(ValueError,'player'):validate_mask(player,player,np.zeros_like(player),control=True)
        candidate[0,0]=True
        with self.assertRaisesRegex(ValueError,'area'):validate_mask(candidate,player,np.zeros_like(player),control=True)

    def test_fill_only_changes_masked_pixels_without_mutating_input(self):
        image=np.arange(12*16*3,dtype=np.uint8).reshape(12,16,3);before=image.copy()
        mask=np.zeros((12,16),bool);mask[4:8,5:7]=True
        modified=apply_fill(image,mask,[167,186,187])
        np.testing.assert_array_equal(image,before)
        np.testing.assert_array_equal(image[~mask],modified[~mask])
        self.assertTrue(np.all(modified[mask]==[167,186,187]))


if __name__=='__main__':unittest.main()
