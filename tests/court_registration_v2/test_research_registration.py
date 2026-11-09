"""Safety/coordinate checks for the separate manually initialized baseline."""
import unittest
import cv2
import numpy as np
from tools.court_registration_v2.research_registration_common import LOCAL,project,polygon_valid,metrics
from tools.court_registration_v2.track_manual_court_baseline import RegistrationTracker,estimate_step,floor_mask


class ResearchRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.H=np.array([[250.,0,180],[0,220,80],[0,0,1.]])

    def test_normalized_coordinates_roundtrip_without_metric_assumptions(self):
        p=project(LOCAL,self.H)
        np.testing.assert_allclose(project(p,np.linalg.inv(self.H)),LOCAL,atol=1e-10)
        self.assertEqual(metrics(p,p,(480,640,3))['pck1'],1.)

    def test_singular_and_horizon_geometry_rejected(self):
        self.assertFalse(polygon_valid(np.zeros((3,3)),LOCAL[[0,2,3,1]])[0])
        bad=self.H.copy();bad[2]=[2,0,-1]
        self.assertFalse(polygon_valid(bad,LOCAL[[0,2,3,1]])[0])

    def test_player_boxes_excluded_from_floor(self):
        mask=floor_mask((480,640,3),self.H,np.array([[250,150,290,210]]))
        self.assertTrue(np.all(mask[130:230,230:310]==0))
        self.assertGreater(np.count_nonzero(mask),1000)

    def test_camera_cut_failure_latches_until_explicit_reinitialization(self):
        track=RegistrationTracker(self.H);a=np.full((480,640),180,np.uint8);b=np.zeros_like(a);mask=np.full_like(a,255)
        result=track.advance(a,b,mask,mask)
        self.assertFalse(result['accepted']);self.assertIn('camera_cut_or_major_appearance_change',result['reasons'])
        result=track.advance(a,a,mask,mask)
        self.assertEqual(result['reasons'],['reinitialization_required'])

    def test_textureless_image_abstains_instead_of_identity_fallback(self):
        a=np.full((480,640),80,np.uint8);mask=np.full_like(a,255)
        result=estimate_step(a,a,mask,mask,project(LOCAL[[0,2,3,1]],self.H))
        self.assertFalse(result['accepted']);self.assertNotIn('H_previous_to_current',result)

    def test_known_small_warp_from_independent_textured_points(self):
        rng=np.random.default_rng(4212)
        a=rng.integers(0,256,(480,640),dtype=np.uint8);a=cv2.GaussianBlur(a,(3,3),.6)
        H=np.array([[1,.001,2.],[.001,1,-1.],[.000001,0,1.]])
        b=cv2.warpPerspective(a,H,(640,480));mask=np.zeros_like(a);mask[30:-30,30:-30]=255
        paint=project(LOCAL[[0,2,3,1]],self.H)
        result=estimate_step(a,b,mask,mask,paint)
        self.assertTrue(result['accepted'],result)
        self.assertLess(np.max(np.linalg.norm(project(paint,np.asarray(result['H_previous_to_current']))-project(paint,H),axis=1)),.25)


if __name__=='__main__':unittest.main()
