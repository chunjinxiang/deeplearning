"""Observed release-chain association: no outcomes, labels or fitted parameters."""
import copy,unittest
import numpy as np
from app.live.matching import release_chain

def fixture():
    p=np.ones((17,3));p[:,2]=.9;p[:,:2]=[50,40]
    p[[5,6],:2]=[[40,40],[60,40]];p[[11,12],:2]=[[40,100],[60,100]];p[9,:2]=[50,15]
    rows=[]
    for tick,y in [(40,35),(42,15),(44,-5),(46,-25),(48,-45),(50,-65)]:
        rows.append(dict(time=tick/30,selection=1,raw=p.copy(),boxes=[['ball',45,y-5,55,y+5]]))
    return rows,[[46,50,-25],[48,50,-45],[50,50,-65]]

class ReleaseChainTests(unittest.TestCase):
    def setUp(self):self.rows,self.track=fixture()
    def match(self):return release_chain(self.rows,self.track,1.5,'left')
    def test_measured_contacts_connect_to_unchanged_flight(self):
        original=copy.deepcopy(self.track);result=self.match()
        self.assertTrue(result['ok']);self.assertEqual(self.track,original)
        self.assertGreaterEqual(len(set(result['contact_ticks'])),2)
        for point in result['release_chain']:
            row=next(r for r in self.rows if round(r['time']*30)==point['tick']);b=row['boxes'][0]
            self.assertEqual(point['xy'],[(b[1]+b[3])/2,(b[2]+b[4])/2])
    def test_anchors_start_after_hand_separation_not_first_head_like_point(self):
        result=self.match();self.assertTrue(result['ok'])
        self.assertEqual(result['anchor_ticks'],[48,50])
        self.assertEqual(result['contact_ticks'],[44,46])
    def test_competing_nearby_detections_do_not_get_ranked_into_certainty(self):
        self.rows[2]['boxes'].append(['ball',47,-10,57,0]);self.assertFalse(self.match()['ok'])
        self.assertIn('ambiguous',self.match()['reason'])
    def test_distant_decoy_is_not_a_competing_path(self):
        self.rows[2]['boxes'].append(['ball',900,900,910,910]);self.assertTrue(self.match()['ok'])
    def test_missing_contact_and_large_gap_are_rejected(self):
        self.rows[2]['boxes']=[];self.rows[1]['boxes']=[];self.assertFalse(self.match()['ok'])
    def test_single_detection_repeated_at_one_tick_is_not_two_contacts(self):
        self.rows=[self.rows[3],self.rows[3],self.rows[4]];self.assertFalse(self.match()['ok'])
    def test_other_flight_cannot_claim_a_near_hand_ball(self):
        self.track=[[t,x+200,y] for t,x,y in self.track];self.assertFalse(self.match()['ok'])
    def test_multiple_anchor_detections_are_ambiguous(self):
        self.rows[3]['boxes'].append(['ball',45,-30,55,-20]);self.assertFalse(self.match()['ok'])
    def test_stationary_near_hand_ball_is_not_departing_flight(self):
        self.track=[[46,50,-25],[48,50,-25]];self.rows[4]['boxes']=[['ball',45,-30,55,-20]]
        self.assertFalse(self.match()['ok'])
    def test_wrong_selected_person_is_not_assigned_the_shot(self):
        for row in self.rows:row['raw'][:,:2]+=np.array([300,0])
        self.assertFalse(self.match()['ok'])
    def test_late_flight_cannot_bridge_a_long_unobserved_release(self):
        for row in self.rows:row['time']+=1
        self.track=[[t+30,x,y] for t,x,y in self.track];self.assertFalse(self.match()['ok'])
    def test_low_confidence_hand_is_withheld(self):
        for row in self.rows:row['raw'][9,2]=.1
        self.assertFalse(self.match()['ok'])
    def test_no_ball_evidence_cannot_create_a_shot_match(self):
        self.track=[];self.assertFalse(self.match()['ok'])

if __name__=='__main__':unittest.main()

