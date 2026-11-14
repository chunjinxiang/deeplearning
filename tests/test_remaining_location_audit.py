"""Prevent a read-only evidence audit from using future positions or bridging IDs."""
from copy import deepcopy
import unittest
from integration.remaining_location_audit import stable_blocks, observe


def rows():
    return [dict(frame=f,track_id='A',scope=['source','session','run','cal'],
                 reliable=True,registration_valid=True,state='accepted',
                 footpoint=[100.,200.],raw_xy=[.5,.5],body_height=200.) for f in range(85,111)]


class RemainingLocationAuditTests(unittest.TestCase):
    def test_stable_history_is_causal_and_does_not_mutate(self):
        data=rows();before=deepcopy(data)
        blocks=stable_blocks(data,100,85,30.)
        self.assertTrue(blocks)
        self.assertTrue(all(len(b)==6 and max(b)<100 for b in blocks))
        self.assertEqual(data,before)

    def test_later_recovery_cannot_supply_shooting_location(self):
        data=rows()
        for r in data:
            if r['frame']<=100:r['state']='contact_suppressed'
        self.assertEqual(stable_blocks(data,100,85,30.),[])

    def test_recent_id_restart_cannot_bridge_old_stable_points(self):
        for field,new in [('track_id','B'),('scope',['source','session','run2','cal'])]:
            data=rows()
            for r in data:
                if r['frame']>=97:r[field]=new
            self.assertEqual(stable_blocks(data,100,85,30.),[])

    def test_suppression_and_outside_support_never_count_as_accepted(self):
        for state in ['contact_suppressed','outside_support','identity_unreliable']:
            data=rows()
            for r in data:r['state']=state
            self.assertEqual(stable_blocks(data,100,85,30.),[])

    def test_moving_points_or_missing_release_abstain(self):
        data=rows()
        for r in data:r['footpoint'][0]=100*(r['frame']%2)
        self.assertEqual(stable_blocks(data,100,85,30.),[])
        self.assertEqual(stable_blocks([r for r in rows() if r['frame']!=100],100,85,30.),[])

    def test_ankle_visibility_does_not_create_a_location(self):
        points=[[0,0,.99] for _ in range(17)]
        result=observe(5,None,None,points)
        self.assertTrue(result['both_ankles_visible'])
        self.assertEqual(result['state'],'missing')
        self.assertIsNone(result['raw_xy'])


if __name__=='__main__':unittest.main()
