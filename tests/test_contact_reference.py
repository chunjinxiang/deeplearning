"""Reference semantics and scope: no physical labels invented from visibility."""
import json
from pathlib import Path
import unittest
from integration.evaluate_contact_reference import window_reference, classify_window


class ContactReferenceTests(unittest.TestCase):
    def test_partial_occlusion_does_not_mean_airborne(self):
        labels=[dict(contact='grounded',visibility='partly_obscured') for _ in range(12)]
        self.assertEqual(window_reference(labels),'grounded_partly_obscured')

    def test_one_airborne_frame_prevents_all_grounded_window(self):
        labels=[dict(contact='grounded',visibility='clear') for _ in range(12)]
        labels[8]['contact']='airborne'
        self.assertEqual(window_reference(labels),'contains_airborne')
        labels[8]['contact']='uncertain'
        self.assertEqual(window_reference(labels),'uncertain_contact')

    def test_missing_identity_or_nonconsecutive_frames_are_unavailable(self):
        row=dict(frame=10,registration_valid=True,reliable=False,track_id=None)
        self.assertEqual(classify_window([row],{},{},{})['status'],'unavailable')
        self.assertEqual(classify_window([row,{**row,'frame':12}],{},{},{})['reason'],
                         'nonconsecutive_reference')

    def test_reference_completeness_and_no_user_confirmation_claim(self):
        root=Path(__file__).resolve().parents[1]
        reference=json.loads((root/'integration/reviews/contact_reference_v1.json').read_text())
        self.assertFalse(reference['user_verified'])
        seen=set()
        for w in reference['windows']:
            self.assertEqual(len(w['frames']),12)
            self.assertEqual(w['frames'],[r['frame'] for r in w['frame_labels']])
            for row in w['frame_labels']:
                self.assertIn(row['contact'],['grounded','airborne','uncertain'])
                self.assertIn(row['visibility'],['clear','partly_obscured'])
                key=(w['shot_id'],row['frame']);self.assertNotIn(key,seen);seen.add(key)
        self.assertEqual(len(seen),180)


if __name__=='__main__':unittest.main()
