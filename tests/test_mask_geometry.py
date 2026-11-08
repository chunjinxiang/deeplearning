"""Geometry correctness, abstention and independent-evaluation safeguards."""
import cv2
import numpy as np
import unittest

from courtvision.mask_geometry import (extract_paint, assign_paint_identity,
    quad_validity, homography_checks, extract_court_lines)


def mask_for(points):
    mask=np.zeros((400,500),np.uint8)
    cv2.fillPoly(mask,[np.asarray(points,np.int32)],1)
    return mask


def check_perspective_quad_and_semantic_order(method):
    abcd=np.array([[140,80],[350,120],[390,310],[60,280]],float)
    g=extract_paint(mask_for(abcd),method)
    assert g['accepted'] and all(g['supported'])
    cue=dict(baseline_hint_xy=[100,180],toward_A=[0,-1])
    names=assign_paint_identity(g,cue)['points']
    assert np.max(np.linalg.norm(np.array([names[k] for k in 'ABCD'])-abcd,axis=1))<2
    # Names must not depend on contour starting index or winding.
    for order in [[1,2,3,0],[3,2,1,0]]:
        shuffled=dict(g,points=np.array(g['points'])[order].tolist(),supported=np.array(g['supported'])[order].tolist())
        other=assign_paint_identity(shuffled,cue)['points']
        assert np.allclose([names[k] for k in 'ABCD'],[other[k] for k in 'ABCD'])



class MaskGeometryTests(unittest.TestCase):
    def test_perspective_polygon(self):
        check_perspective_quad_and_semantic_order('polygon')

    def test_perspective_lines(self):
        check_perspective_quad_and_semantic_order('boundary_lines')

    def test_mask_does_not_claim_identity_without_a_cue(self):
        g=extract_paint(mask_for([[100,100],[300,100],[300,300],[100,300]]))
        assert all(p is None for p in assign_paint_identity(g,None)['points'].values())


    def test_clipped_corners_are_missing_and_cannot_make_homography(self):
        g=extract_paint(mask_for([[0,100],[300,100],[300,300],[0,300]]))
        assert sum(g['supported'])==2
        named=assign_paint_identity(g,dict(baseline_hint_xy=[0,200],toward_A=[0,-1]))['points']
        assert named['A'] is None and named['D'] is None
        assert not homography_checks(named,(400,500))['available']


    def test_empty_and_multiple_baskets_abstain(self):
        assert not extract_paint(np.zeros((400,500),np.uint8))['accepted']
        m=mask_for([[20,20],[100,20],[100,100],[20,100]])
        cv2.rectangle(m,(300,200),(450,350),1,-1)
        assert not extract_paint(m)['accepted']


    def test_mask_schema_is_not_silently_reinterpreted(self):
        with self.assertRaisesRegex(ValueError,'binary'):
            extract_paint(np.full((100,100),3,np.uint8))


    def test_degenerate_correspondences_rejected(self):
        assert not quad_validity([[10,10],[20,20],[30,30],[40,40]],(100,100))[0]
        assert not homography_checks(dict(zip('ABCD',[[10,10],[20,20],[30,30],[40,40]])),(100,100))['available']


    def test_zero_four_point_residual_does_not_prove_accuracy(self):
        gt=dict(zip('ABCD',[[100,100],[300,100],[300,300],[100,300]]))
        wrong={k:[v[0]+25,v[1]+12] for k,v in gt.items()}
        r=homography_checks(wrong,(400,500),gt)
        assert r['numerically_valid'] and r['fit_reprojection_pixels']<.001
        assert r['reference_grid_mean_error_pixels']>25
        assert not r['metric_geometry_verified']


    def test_missing_semantic_lines_do_not_generate_corners(self):
        r=extract_court_lines(np.zeros((400,500),np.uint8),[0,-1])
        assert not r['accepted'] and not r['points']


if __name__ == '__main__':
    unittest.main()
