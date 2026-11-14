"""Causality/preservation tests, not empirical floor-contact accuracy."""
from copy import deepcopy
import unittest
import numpy as np
from integration.persistent_contact_recovery import check_at,recovery_probe,stability_metrics


def observations():
    frames={};boxes={};points={}
    for f in range(60,101):
        box=np.array([0.,0.,100.,200.]); k=np.zeros((17,3));k[:,2]=.9
        for hip,knee,ankle,x in [(11,13,15,30),(12,14,16,70)]:
            k[hip,:2]=[x,90];k[knee,:2]=[x,140];k[ankle,:2]=[x,190]
        p=dict(xyxy=box.tolist(),confidence=.95,footpoint=[50,200],court_xy=[.5,.5],
            mapping_status='mapped',reasons=[],association=dict(id='A',reliable=True),
            position_estimate=dict(status='suppressed',reasons=['floor_contact_uncertain','prolonged_contact_uncertainty']))
        frames[f]=dict(frame_index=f,source_sha256='source',session_id='s',run_id='r',calibration_id='c',
            registration=dict(valid=True,H_image_to_local=np.eye(3).tolist()),players=[p])
        boxes[f]=box;points[f]=k
    record=dict(source_sha256='source',court=dict(xy=None),shooter=dict(release_frame=100,track_id='A'))
    return record,frames,boxes,points


class PersistentRecoveryTests(unittest.TestCase):
    def test_stationary_support_is_only_a_candidate_and_no_mutation(self):
        r,f,b,p=observations();before=deepcopy((r,f))
        out=recovery_probe(r,f,b,p,85,30.)
        self.assertEqual(out['status'],'candidate')
        self.assertLess(out['position_frame'],100)
        self.assertFalse(out['measured_floor_contact'])
        self.assertFalse(out['backend_suppression_cleared'])
        self.assertEqual((r,f),before)

    def test_existing_location_bypasses_recovery_unchanged(self):
        r,f,b,p=observations();r['court']['xy']=[.1,.2];before=deepcopy(r)
        self.assertEqual(recovery_probe(r,{}, {},{},85,30.)['status'],'unchanged')
        self.assertEqual(r,before)

    def test_future_frames_never_fill_history(self):
        r,f,b,p=observations();del p[90]
        self.assertFalse(check_at(99,f,b,p,30.)['passed'])
        p[101]=p[99].copy()
        self.assertFalse(check_at(99,f,b,p,30.)['passed'])

    def test_identity_scope_and_registration_interruptions_abstain(self):
        for kind in ['identity','scope','registration']:
            r,f,b,p=observations()
            if kind=='identity':f[95]['players'][0]['association']['id']='B'
            elif kind=='scope':f[95]['run_id']='other'
            else:f[95]['registration']['valid']=False
            self.assertFalse(check_at(99,f,b,p,30.)['passed'])
            self.assertEqual(recovery_probe(r,f,b,p,85,30.)['status'],'withheld')

    def test_rising_feet_low_confidence_and_projection_drift_fail(self):
        for kind in ['rise','confidence','projection']:
            r,f,b,p=observations()
            for i in range(81,100):
                if kind=='rise':p[i][[15,16],1]-=(i-81)*2
                elif kind=='confidence':p[i][16,2]=.1
                else:f[i]['players'][0]['court_xy'][0]+=(i-81)*.01
            self.assertFalse(check_at(99,f,b,p,30.)['passed'])

    def test_warning_is_required_not_time_alone(self):
        r,f,b,p=observations();f[100]['players'][0]['position_estimate']['reasons']=[]
        self.assertEqual(recovery_probe(r,f,b,p,85,30.)['reason'],'not_prolonged_contact_suppression')

    def test_invalid_projection_and_singular_warp_abstain(self):
        r,f,b,p=observations();f[90]['players'][0]['court_xy']=None
        self.assertEqual(check_at(99,f,b,p,30.)['reason'],'outside_mapping_support')
        r,f,b,p=observations();f[81]['registration']['H_image_to_local']=np.zeros((3,3)).tolist()
        self.assertEqual(check_at(99,f,b,p,30.)['reason'],'unstable_camera_compensation')

    def test_stability_does_not_prove_floor_contact(self):
        # A stationary elevated/occluded skeleton can satisfy motion constraints.
        # This known limitation is why the experiment cannot authorize app points.
        r,f,b,p=observations()
        for k in p.values():k[:,1]-=40
        self.assertTrue(check_at(99,f,b,p,30.)['passed'])


if __name__=='__main__':unittest.main()
