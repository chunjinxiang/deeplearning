"""Peak extraction must be image-space only, deterministic and correctly scaled."""
import unittest
import numpy as np

from tools.court_registration_v2.analyze_top5_court_heatmaps import separated_local_peaks,heatmap_to_native,coordinate_checks
from courtvision.landmark_cnn import letterbox,to_canvas


class Top5Tests(unittest.TestCase):
    def test_adjacent_modes_suppressed_and_distant_modes_retained(self):
        p=np.zeros((50,50),np.float32)
        for x,y,value in [(10,10,1.),(14,10,.9),(22,10,.8),(35,10,.7),(10,30,.6),(22,30,.5),(35,30,.4)]:p[y,x]=value
        selected,raw=separated_local_peaks(p,6)
        self.assertEqual(len(raw),7)
        self.assertEqual([q['heatmap_xy'] for q in selected[:5]],[[10,10],[22,10],[35,10],[10,30],[22,30]])
        self.assertTrue(all(np.linalg.norm(np.array(a['heatmap_xy'])-b['heatmap_xy'])>6
                            for i,a in enumerate(selected) for b in selected[i+1:]))

    def test_flat_plateau_is_one_mode_with_stable_tie(self):
        p=np.zeros((20,20),np.float32);p[5:8,6:9]=1
        selected,_=separated_local_peaks(p)
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]['heatmap_xy'],[6,5])
        self.assertEqual(len(separated_local_peaks(np.ones((20,20),np.float32))[0]),1)

    def test_empty_or_invalid_map_does_not_fabricate_candidates(self):
        self.assertEqual(separated_local_peaks(np.zeros((20,20),np.float32))[0],[])
        for p in [np.full((3,3),np.nan),np.full((3,3),-1.),np.zeros(4)]:
            with self.assertRaises(ValueError):separated_local_peaks(p)

    def test_padding_peak_not_filtered(self):
        _,tr=letterbox(np.zeros((1080,1920,3),np.uint8),384)
        p=np.zeros((192,192),np.float32);p[0,5]=1.;p[70,10]=.8
        selected,_=separated_local_peaks(p)
        native=heatmap_to_native([q['heatmap_xy'] for q in selected],tr,p.shape)
        self.assertLess(native[0,1],0)
        np.testing.assert_allclose(native[1],[104.5,284.5])

    def test_native_pixel_centers_and_both_padding_axes(self):
        for h,w in [(1080,1920),(1920,1080),(777,1000)]:
            _,tr=letterbox(np.zeros((h,w,3),np.uint8),384)
            gt=np.array([[w*.2,h*.3],[w*.7,h*.8]])
            heat=(to_canvas(gt,tr)+.5)/2-.5
            np.testing.assert_allclose(heatmap_to_native(heat,tr,(192,192)),gt,atol=.001)

    def test_synthetic_peaks_decode_to_correct_native_landmarks(self):
        _,tr=letterbox(np.zeros((1080,1920,3),np.uint8),384)
        gt=np.array([[702.62,674.97],[1175.86,670.32],[692.38,785.07],[1482.34,767.64]])
        result=coordinate_checks(tr,gt)
        self.assertTrue(result['synthetic_all_four_pck1'])
        self.assertLess(result['roundtrip_max_error_px'],.001)


if __name__=='__main__':unittest.main()
