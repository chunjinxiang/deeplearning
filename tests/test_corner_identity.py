import json
import unittest
import cv2
import numpy as np

from courtvision.corner_identity import arc_evidence,infer_identity,ordered_from_baseline,resolve_hypotheses


def synthetic_scene():
    p=np.array([[180,200],[180,450],[400,450],[400,200]],float)
    image=np.full((640,640,3),25,np.uint8)
    cv2.polylines(image,[p.astype(np.int32)],True,(240,240,240),2)
    cv2.ellipse(image,(290,450),(81,78),0,0,180,(240,240,240),2)
    g=dict(accepted=True,points=p.tolist(),supported=[True]*4,reason='synthetic observed geometry')
    return image,g


class CornerIdentityTests(unittest.TestCase):
    def test_arc_selects_baseline_opposite_free_throw(self):
        rgb,g=synthetic_scene();r=infer_identity(rgb,g,'native_video_pixel_match')
        self.assertEqual(r['baseline_edge'],3)
        self.assertEqual(r['status'],'assigned')
        self.assertEqual({tuple(r['points']['A']),tuple(r['points']['D'])},{(180.,200.),(400.,200.)})

    def test_unknown_parity_abstains_despite_strong_arc(self):
        rgb,g=synthetic_scene();r=infer_identity(rgb,g,'unknown_per_image_flip_after_augmentation')
        self.assertEqual(r['status'],'ambiguous')
        self.assertTrue(all(v is None for v in r['points'].values()))
        self.assertEqual(len(r['symmetric_orders']),2)

    def test_competing_context_abstains(self):
        _,g=synthetic_scene()
        h=[dict(baseline_edge=i,score=.8,on_support=.9,coverage=1.) for i in range(4)]
        r=resolve_hypotheses(g,h,'native_video_pixel_match')
        self.assertEqual(r['status'],'abstain')

    def test_explicit_line_baseline_does_not_supply_unknown_handedness(self):
        rgb,g=synthetic_scene();r=infer_identity(rgb,g,'unknown',explicit_baseline_edge=3)
        self.assertEqual(r['status'],'ambiguous')

    def test_partial_geometry_is_not_completed(self):
        rgb,g=synthetic_scene();g['supported'][0]=False
        r=infer_identity(rgb,g,'native_video_pixel_match')
        self.assertEqual(r['status'],'abstain')
        self.assertTrue(all(x is None for x in r['points'].values()))

    def test_baseline_order_invariant_to_contour_start_and_winding(self):
        _,g=synthetic_scene();p=np.array(g['points'])
        wanted=p[ordered_from_baseline(p,3)]
        for reordered in [p[[1,2,3,0]],p[::-1]]:
            edge=next(i for i in range(4) if set(map(tuple,reordered[[i,(i+1)%4]]))==set(map(tuple,p[[3,0]])))
            np.testing.assert_allclose(reordered[ordered_from_baseline(reordered,edge)],wanted)

    def test_sampling_near_image_border_is_safe(self):
        rgb,_=synthetic_scene()
        for p in [[[10,10],[300,15],[636.9,450],[1,620]],[[500,50],[220,100],[300,200],[500,210]]]:
            h=arc_evidence(rgb,p)
            self.assertEqual(len(h),4)
            json.dumps(h,allow_nan=False)

    def test_inference_interface_has_no_label_or_manual_cue_input(self):
        import inspect
        self.assertEqual(list(inspect.signature(infer_identity).parameters),['rgb','geometry','reflection_provenance','explicit_baseline_edge'])


if __name__=='__main__':unittest.main()
