import unittest
import cv2
import numpy as np
from courtvision.court_registration_v2.court_plane_registration import red_floor_mask,fit_static_plane,project,bootstrap_uncertainty,boundary_evidence


class CourtPlaneTests(unittest.TestCase):
    def test_floor_mask_excludes_grass_and_obstacles(self):
        im=np.full((240,400,3),(40,140,50),np.uint8)
        im[70:]=(65,65,150)
        mask=red_floor_mask(im,[(180,100,220,190)])
        self.assertEqual(int(mask[40,100]),0)
        self.assertEqual(int(mask[150,200]),0)
        self.assertEqual(int(mask[150,100]),255)

    def test_known_planar_motion_and_no_texture_rejection(self):
        cv2.setNumThreads(2)
        rng=np.random.default_rng(42);im=rng.integers(0,256,(320,480,3),dtype=np.uint8)
        H=np.float64([[1,0,6],[0,1,4],[0,0,1]])
        target=cv2.warpPerspective(im,H,(480,320));mask=np.zeros((320,480),np.uint8);mask[30:290,30:450]=255
        r=fit_static_plane(im,target,mask,mask)
        self.assertTrue(r['accepted'],r['reasons'])
        points=np.float64([[100,100],[350,100],[100,230],[350,230]])
        np.testing.assert_allclose(project(points,np.asarray(r['H'])),project(points,H),atol=.5)
        self.assertLess(float(max(bootstrap_uncertainty(r,points,samples=20))),.5)
        self.assertFalse(fit_static_plane(np.zeros_like(im),np.zeros_like(im),mask,mask)['accepted'])

    def test_line_interior_occlusion_cannot_hide_behind_visible_endpoints(self):
        im=np.zeros((100,200,3),np.uint8);cv2.line(im,(20,50),(180,50),(255,255,255),2)
        mask=np.full((100,200),255,np.uint8);mask[:,80:120]=0
        result=boundary_evidence([[20,50],[180,50]],np.eye(3),im,mask,step=4)
        self.assertEqual(result['inside_fraction'],1)
        self.assertLess(result['static_visible_fraction'],.9)
        result=boundary_evidence([[-10,50],[180,50]],np.eye(3),im,mask)
        self.assertLess(result['inside_fraction'],1)


if __name__=='__main__':unittest.main()
