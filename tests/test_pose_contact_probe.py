"""Sanity checks, not an empirical ground-contact accuracy benchmark."""
from copy import deepcopy
import unittest
import numpy as np
from integration.pose_contact_probe import support_metrics, probe


def planted_extension():
    points=np.zeros((12,17,3));points[:,:,2]=.95
    for i,t in enumerate(np.linspace(0,1,12)):
        for hip,knee,ankle,x in [(11,13,15,-20),(12,14,16,20)]:
            points[i,hip,:2]=[x,110-50*t]
            points[i,knee,:2]=[x-30*(1-t),140-10*t]
            points[i,ankle,:2]=[x,180]
    boxes=np.tile([-100,-15,100,185.],(12,1))
    feet=np.tile([0,185.],(12,1));xy=np.tile([.5,.5],(12,1))
    homographies=np.tile(np.eye(3),(12,1,1))
    return points,boxes,feet,xy,homographies


class PoseContactTests(unittest.TestCase):
    def test_planted_extension_signature_and_no_mutation(self):
        args=planted_extension();before=deepcopy(args)
        self.assertTrue(support_metrics(*args)['passed'])
        for a,b in zip(args,before):np.testing.assert_array_equal(a,b)

    def test_stationary_apex_is_not_ground_contact(self):
        args=list(planted_extension());args[0][:]=args[0][-1]
        result=support_metrics(*args)
        self.assertFalse(result['passed']);self.assertIn('no_supported_hip_rise',result['reason'])

    def test_rising_feet_even_with_leg_extension_abstain(self):
        args=list(planted_extension());rise=np.linspace(0,30,12)
        args[0][:,:,1]-=rise[:,None];args[2][:,1]-=rise
        result=support_metrics(*args)
        self.assertFalse(result['passed']);self.assertIn('ankles_rising',result['reason'])

    def test_walking_or_unreliable_joint_abstain(self):
        args=list(planted_extension());args[0][:,15,0]+=np.linspace(0,40,12)
        self.assertFalse(support_metrics(*args)['passed'])
        args=list(planted_extension());args[0][5,16,2]=.1
        self.assertEqual(support_metrics(*args)['reason'],'lower_body_visibility_insufficient')

    def test_bad_mapping_or_camera_warp_abstain(self):
        args=list(planted_extension());args[3][:,0]=np.linspace(0,1,12)
        self.assertIn('projection_not_stable',support_metrics(*args)['reason'])
        args=list(planted_extension());args[4][1,2,:]=0
        self.assertEqual(support_metrics(*args)['reason'],'unstable_camera_compensation')

    def test_identity_and_registration_required(self):
        record=dict(source_sha256='source',shooter=dict(track_id=None,release_frame=100))
        self.assertEqual(probe(record,{}, {},{},85,30.)['reason'],'release_identity_unavailable')
        record['shooter']['track_id']='A'
        self.assertEqual(probe(record,{}, {},{},85,30.)['reason'],'release_registration_unavailable')

    def test_future_pose_frames_cannot_recover_contact(self):
        record=dict(source_sha256='source',shooter=dict(track_id='A',release_frame=100))
        p=dict(confidence=.9,xyxy=[0,0,100,200],association=dict(id='A',reliable=True),
               position_estimate=dict(reasons=['prolonged_contact_uncertainty']))
        row=dict(frame_index=100,source_sha256='source',session_id='s',run_id='r',calibration_id='c',
                 registration=dict(valid=True),players=[p])
        result=probe(record,{100:row},{100:np.array([0,0,100,200])},
                     {f:np.ones((17,3)) for f in range(100,115)},85,30.)
        self.assertEqual(result['status'],'withheld');self.assertEqual(result['windows'],[])


if __name__=='__main__':unittest.main()
