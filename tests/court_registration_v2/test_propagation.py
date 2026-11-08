"""Safety and real optical-flow contracts for the isolated Phase 3A helper."""
from copy import deepcopy
import unittest
import cv2
import numpy as np

from courtvision.court_registration_v2.core import empty_annotation, validate
from courtvision.court_registration_v2.propagation import (
    source_vertices, track_vertices, propagated_draft)


class PropagationTests(unittest.TestCase):
    def images(self):
        rng = np.random.default_rng(12)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (300, 400), np.uint8), (3, 3), .6)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Reflection avoids adding a new high-contrast black border to the
        # tiny coarse pyramid; appearance loss/occlusion is tested separately.
        target = cv2.warpAffine(image, np.float32([[1,0,3],[0,1,2]]), (400,300),
                                borderMode=cv2.BORDER_REFLECT_101)
        points = [dict(feature_id='synthetic', vertex_index=i, source_xy=[x,y])
                  for i,(x,y) in enumerate(( (x,y) for y in [60,150,240] for x in [60,130,200,270,340] ))]
        return image, target, points

    def test_known_translation_native_coordinates(self):
        a,b,points = self.images()
        result = track_vertices(a,b,points,source_recording='clip',target_recording='clip')
        accepted = [r for r in result['records'] if r['accepted']]
        self.assertGreaterEqual(len(accepted), 13)
        for r in accepted:
            np.testing.assert_allclose(np.subtract(r['candidate_xy'],r['source_xy']),[3,2],atol=.15)
            self.assertLess(r['fb_error_px'], .2)
            self.assertTrue(0 <= r['quality_score'] <= 1)

    def test_different_recording_or_grid_rejected(self):
        a,b,points = self.images()
        with self.assertRaisesRegex(ValueError,'same recording'):
            track_vertices(a,b,points,source_recording='a',target_recording='b')
        with self.assertRaisesRegex(ValueError,'grids'):
            track_vertices(a,b[:100],points,source_recording='a',target_recording='a')

    def test_blank_and_occluded_patches_do_not_become_labels(self):
        a,b,points = self.images()
        result = track_vertices(a,np.zeros_like(b),points,source_recording='a',target_recording='a')
        self.assertFalse(any(r['accepted'] for r in result['records']))
        b[125:180,175:230] = 0
        result = track_vertices(a,b,points,source_recording='a',target_recording='a')
        middle = next(r for r in result['records'] if r['source_xy']==[200,150])
        self.assertFalse(middle['accepted'])
        self.assertTrue(middle['reasons'])

    def test_border_rejected_without_padding_guess(self):
        a,b,points = self.images()
        points.append(dict(feature_id='border',vertex_index=0,source_xy=[3,150]))
        result = track_vertices(a,b,points,source_recording='a',target_recording='a')
        self.assertIn('patch_crosses_image_border',result['records'][-1]['reasons'])
        self.assertFalse(result['records'][-1]['accepted'])

    def test_partial_arc_withheld_and_source_preserved(self):
        entry=dict(image_id='source',path='synthetic.png',sha256='synthetic',width=400,height=300,
                   court_id='court',recording_id='clip')
        doc=empty_annotation(entry)
        doc.update(review_status='reviewed',reviewer='human')
        doc['orientation'].update(visible_end='end_0',end_0_anchor='basket',side_0_anchor='wall',confirmed=True)
        doc['features']['end_0.paint_baseline.side_0']=dict(pixels=[[50,50]],state='visible',confirmed=True,origin='manual')
        doc['features']['end_0.threepoint_arc']=dict(pixels=[[50,100],[100,140],[150,100]],state='visible',confirmed=True,origin='manual')
        doc['features']['sideline.side_1'].update(state='not_visible',confirmed=True)
        before=deepcopy(doc)
        records=[dict(**v,candidate_xy=np.add(v['source_xy'],[3,2]).tolist(),accepted=True,quality_score=.9)
                 for v in source_vertices(doc)]
        records[2]['accepted']=False
        target=dict(entry,image_id='target')
        draft,summary=propagated_draft(doc,target,dict(records=records))
        self.assertEqual(draft['features']['end_0.threepoint_arc']['pixels'],[])
        self.assertEqual(draft['features']['end_0.threepoint_arc']['state'],'unannotated')
        self.assertEqual(draft['features']['end_0.paint_baseline.side_0']['state'],'uncertain')
        self.assertFalse(any(f['confirmed'] for f in draft['features'].values()))
        self.assertEqual(draft['features']['sideline.side_1']['state'],'unannotated')
        self.assertFalse(draft['orientation']['confirmed'])
        self.assertEqual(draft['reviewer'],'')
        self.assertEqual(draft['review_status'],'draft')
        self.assertEqual(doc,before)
        self.assertTrue(validate(draft))
        with self.assertRaisesRegex(ValueError,'recordings'):
            propagated_draft(doc,dict(target,recording_id='another'),dict(records=records))
        with self.assertRaisesRegex(ValueError,'grids'):
            propagated_draft(doc,dict(target,width=800),dict(records=records))
        with self.assertRaisesRegex(ValueError,'court identity'):
            propagated_draft(doc,dict(target,court_id='different_court'),dict(records=records))

    def test_vertex_identity_mismatch_rejected(self):
        entry=dict(image_id='source',path='synthetic.png',sha256='synthetic',width=400,height=300,
                   court_id='court',recording_id='clip')
        doc=empty_annotation(entry)
        doc.update(review_status='reviewed',reviewer='human')
        doc['orientation'].update(visible_end='end_0',end_0_anchor='basket',side_0_anchor='wall',confirmed=True)
        doc['features']['end_0.paint_baseline.side_0']=dict(pixels=[[50,50]],state='visible',confirmed=True,origin='manual')
        with self.assertRaisesRegex(ValueError,'identities'):
            propagated_draft(doc,dict(entry,image_id='target'),dict(records=[]))


if __name__=='__main__':unittest.main()
