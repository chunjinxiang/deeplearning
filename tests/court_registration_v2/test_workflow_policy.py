"""Exclusions apply even to stale manifests and renamed source derivatives."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from courtvision.court_registration_v2 import learning, workflow_policy as policy
from courtvision.court_registration_v2.core import read_json, write_json
from courtvision.court_registration_v2.propagation import track_vertices, propagated_draft
from courtvision.court_registration_v2.registration_assistance import propose


class WorkflowPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.policy = self.root/'policy.json'
        write_json(self.policy, dict(exclusions=[dict(status='excluded_by_user',reason='scope decision',
            recording_ids=['excluded.mp4'],court_group_ids=['excluded_court'],video_sha256=['video_hash'],
            image_sha256=['image_hash'],image_ids=['excluded_frame'],image_paths=['frames/excluded.png'])]))
        self.patcher=patch.object(policy,'POLICY_PATH',self.policy);self.patcher.start()

    def tearDown(self):
        self.patcher.stop();self.temp.cleanup()

    def test_recording_hash_group_and_derived_identity_all_exclude(self):
        for e in [dict(recording_id='EXCLUDED.MP4'),dict(source=dict(video_sha256='video_hash')),
                  dict(image_sha256='image_hash'),dict(court_group='excluded_court'),
                  dict(image_id='excluded_frame_seed_renamed'),dict(path='D:\\archive\\excluded.png')]:
            with self.subTest(entry=e):self.assertEqual(policy.exclusion_reason(e),'scope decision')
        self.assertIsNone(policy.exclusion_reason(dict(recording_id='color.mp4')))

    def test_stale_gui_filters_and_all_excluded_explains(self):
        active=dict(recording_id='color.mp4');old=dict(recording_id='excluded.mp4')
        self.assertEqual(policy.annotation_entries(dict(images=[old,active])),[active])
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            policy.annotation_entries(dict(images=[old]))
        with self.assertRaisesRegex(ValueError,'scope decision'):
            policy.annotation_entries(dict(images=[],exclusion_reason='scope decision'))

    def test_old_registry_exclusion_precedes_annotation_or_image_loading(self):
        (self.root/'annotations').mkdir()
        registry=dict(groups=[dict(court_group_id='excluded_court',split='validation')],
                      images=[dict(image_id='renamed',court_id='excluded_court',path='missing.png')])
        with patch.object(learning,'DATA',self.root):
            records,issues=learning.collect(registry)
        self.assertEqual(records,[]);self.assertEqual(issues[0]['reason'],'excluded_by_user')
        row=dict(image_id='excluded_frame',image_path='does_not_exist.png')
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            learning.V2Dataset([row])

    def test_evaluation_and_target_export_reject_excluded_before_model(self):
        dataset=type('Dataset',(),dict(records=[dict(image_id='excluded_frame')]))()
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            learning.evaluate(None,dataset,'cpu')
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            learning.targets(dict(image=dict(recording_id='excluded.mp4')))

    def test_both_propagation_implementations_reject_excluded(self):
        source=dict(image=dict(recording_id='excluded.mp4'))
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            propose(source,{},None,None)
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            propagated_draft(source,{},dict(records=[]))
        with self.assertRaisesRegex(ValueError,'excluded_by_user'):
            track_vertices(None,None,[],source_recording='excluded.mp4',target_recording='excluded.mp4')


if __name__=='__main__':unittest.main()
