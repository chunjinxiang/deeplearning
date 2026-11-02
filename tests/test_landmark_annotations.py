"""Annotation integrity and dataset leakage contracts; no model or GUI required."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from courtvision.landmark_annotations import (Dataset, AnnotationEditor, Viewport, default_schema,
    digest_file, empty_annotation, read_image, read_json, split_proposal, training_targets,
    validate_annotation, validate_schema)
from courtvision.camera_alignment import canonical_paint
from tools.prepare_court_landmarks import (select_diverse, extract, export_reviewed,
    unusable_frame_reason, archive_unlabeled_uniform_frames)


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = Dataset(self.root/'dataset')
        self.image = np.full((120,200,3), 140, dtype=np.uint8)
        self.entry = self.dataset.add_image(self.image, dict(kind='test_fixture', path='fixture'), 'court_a')

    def tearDown(self):
        self.temp.cleanup()

    def document(self):
        return empty_annotation(self.entry, self.dataset.schema)

    def partial(self):
        doc = self.document()
        for row, state, xy in zip(doc['landmarks'], ['visible','not_visible','uncertain','not_visible'],
                                 [[12.125,43.75],None,[90.,80.],None]):
            row.update(state=state, xy=xy)
        doc['review_status'] = 'reviewed'
        return doc

    def test_schema_reuses_existing_court_geometry(self):
        schema = default_schema()
        np.testing.assert_allclose([r['court_xy'] for r in schema['landmarks']], canonical_paint())
        self.assertEqual([r['id'] for r in schema['landmarks']], list('ABCD'))

    def test_additional_named_landmark_supported(self):
        schema = default_schema()
        schema['schema_id'] = 'extended_v1'
        schema['landmarks'].append(dict(id='hoop_center', name='Hoop center', court_xy=[7.5,1.575]))
        validate_schema(schema)
        data = Dataset(self.root/'extended', schema)
        item = data.add_image(self.image,dict(kind='fixture'),'court_a')
        self.assertEqual(len(data.load(item)[0]['landmarks']),5)

    def test_duplicate_schema_id_rejected(self):
        schema = default_schema()
        schema['landmarks'][1]['id'] = 'A'
        with self.assertRaisesRegex(ValueError,'unique'):
            validate_schema(schema)

    def test_duplicate_json_keys_rejected(self):
        path = self.root/'bad.json'
        path.write_text('{"A":1,"A":2}')
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            read_json(path)

    def test_duplicate_or_unknown_annotation_ids_rejected(self):
        for key in ('A','extra'):
            doc = self.document()
            doc['landmarks'][1]['id'] = key
            with self.assertRaisesRegex(ValueError,'IDs/order'):
                validate_annotation(doc,self.entry,self.dataset.schema)

    def test_out_of_bounds_and_nonfinite_pixels_rejected(self):
        for xy in ([-1,2],[200,0],[0,120],[float('nan'),4],[True,2]):
            doc = self.document()
            doc['landmarks'][0].update(state='visible',xy=xy)
            with self.assertRaises(ValueError):
                validate_annotation(doc,self.entry,self.dataset.schema)

    def test_hidden_coordinates_rejected(self):
        doc = self.document()
        doc['landmarks'][1].update(state='not_visible',xy=[10,10])
        with self.assertRaisesRegex(ValueError,'null'):
            validate_annotation(doc,self.entry,self.dataset.schema)

    def test_partial_reviewed_roundtrip_and_native_preview(self):
        original = digest_file(self.dataset.image_path(self.entry))
        doc = self.partial()
        self.dataset.save(self.entry,doc,None)
        restored, _ = Dataset(self.root/'dataset').load(self.entry)
        self.assertEqual(restored,doc)
        self.assertIsNone(restored['landmarks'][1]['xy'])
        self.assertEqual(restored['landmarks'][2]['state'],'uncertain')
        self.assertEqual(read_image(self.dataset.paths(self.entry)[2]).shape,self.image.shape)
        self.assertEqual(digest_file(self.dataset.image_path(self.entry)),original)

    def test_incomplete_review_rejected_draft_allowed(self):
        doc = self.document()
        self.dataset.save(self.entry,doc,None)
        doc['review_status'] = 'reviewed'
        with self.assertRaisesRegex(ValueError,'visibility'):
            validate_annotation(doc,self.entry,self.dataset.schema)

    def test_crossed_paint_cannot_be_reviewed(self):
        doc = self.document()
        for row,xy in zip(doc['landmarks'],[[10,10],[80,80],[80,10],[10,80]]):
            row.update(state='visible',xy=xy)
        doc['review_status'] = 'reviewed'
        with self.assertRaisesRegex(ValueError,'non-crossing'):
            validate_annotation(doc,self.entry,self.dataset.schema)

    def test_pixels_and_visibility_use_separate_masks(self):
        targets = training_targets(self.partial())
        self.assertEqual(targets['coordinate_mask'],[True,False,False,False])
        self.assertEqual(targets['visibility_mask'],[True,True,False,True])
        self.assertEqual(targets['visibility_target'],[1,0,0,0])
        self.assertFalse(targets['geometry_compatible'])
        np.testing.assert_allclose(targets['xy_normalized'][0],[12.125/200,43.75/120])

    def test_drafts_cannot_supervise_training(self):
        self.assertFalse(any(training_targets(self.document())['coordinate_mask']))
        result = export_reviewed(self.dataset)
        self.assertEqual(result['records'],[])

    def test_navigation_after_save_does_not_hide_reviewed_export(self):
        doc = self.partial()
        self.dataset.save(self.entry,doc,None)
        self.dataset.draft(self.entry,deepcopy(doc))
        self.assertFalse(self.dataset.paths(self.entry)[1].exists())
        self.assertEqual(len(export_reviewed(self.dataset)['records']),1)

    def test_provenance_and_definition_tampering_rejected(self):
        doc = self.document()
        doc['image']['width'] = 999
        with self.assertRaisesRegex(ValueError,'provenance'):
            validate_annotation(doc,self.entry,self.dataset.schema)

    def test_native_image_tampering_detected(self):
        self.dataset.image_path(self.entry).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):
            self.dataset.load_image(self.entry)

    def test_original_candidate_and_image_not_overwritten_on_reimport(self):
        source = dict(kind='photo',path='second')
        coords = [[10,10],[10,80],[90,80],[90,10]]
        entry = self.dataset.add_image(self.image,source,'court_a',label_candidate=coords)
        doc,token = self.dataset.load(entry)
        self.assertEqual(doc['review_status'],'draft')
        doc['notes'] = 'manual revision'
        self.dataset.save(entry,doc,token)
        self.dataset.add_image(self.image,source,'court_a',label_candidate=coords)
        self.assertEqual(self.dataset.load(entry)[0]['notes'],'manual revision')
        self.assertEqual(len(self.dataset.entries),2)

    def test_undo_reset_and_interrupted_session_recovery(self):
        editor = AnnotationEditor(self.dataset,self.entry)
        editor.set_point('B','not_visible')
        editor.set_point('A','visible',[1.25,2.5])
        editor.reset()
        editor.undo()
        restored = AnnotationEditor(Dataset(self.root/'dataset'),self.entry)
        self.assertEqual(restored.document['landmarks'][0]['xy'],[1.25,2.5])
        self.assertEqual(restored.document['landmarks'][1]['state'],'not_visible')

    def test_saved_revisions_and_stale_editor_rejection(self):
        doc = self.document()
        token = self.dataset.save(self.entry,doc,None)
        stale = deepcopy(doc)
        doc['notes'] = 'new revision'
        self.dataset.save(self.entry,doc,token)
        with self.assertRaisesRegex(ValueError,'another editor'):
            self.dataset.save(self.entry,stale,token)
        self.assertEqual(len(list((self.dataset.root/'labels/.history').glob('*.json'))),1)

    def test_viewport_coordinate_invariance_under_fit_zoom_pan(self):
        view = Viewport()
        view.fit(3840,2160,1100,650)
        before = view.to_image(412,246)
        view.zoom(2.3,412,246)
        np.testing.assert_allclose(view.to_image(412,246),before)
        view.offset_x += 51
        view.offset_y -= 33
        for xy in ([0,0],[3839,2159],[1200.125,600.75]):
            np.testing.assert_allclose(view.to_image(*view.to_screen(*xy)),xy,atol=1e-9)

    def test_split_links_video_court_upstream_and_duplicates_transitively(self):
        entries = []
        for i in range(7):
            entries.append(dict(image_id=str(i),court_group=f'court{i}',pixel_sha256=f'pixels{i}',source={}))
        entries[0]['source']['video_sha256'] = entries[1]['source']['video_sha256'] = 'video'
        entries[1]['court_group'] = entries[2]['court_group'] = 'same_court'
        entries[2]['source']['upstream_group'] = entries[3]['source']['upstream_group'] = 'augmentation'
        entries[3]['pixel_sha256'] = entries[4]['pixel_sha256'] = 'duplicate'
        groups = split_proposal(entries)['groups']
        linked = next(r for r in groups if '0' in r['image_ids'])
        self.assertEqual(set(linked['image_ids']),set('01234'))
        self.assertEqual(len(groups),3)

    def test_static_scene_sampling_does_not_fill_budget(self):
        self.assertEqual(select_diverse([0,100,200],np.zeros((3,4)),maximum=3,
                                       min_gap_frames=50,threshold=.04),[0])

    def test_sampling_enforces_temporal_gap_and_limit(self):
        selected = select_diverse([0,10,20,100],[[0],[.9],[.8],[.5]],maximum=3,
                                  min_gap_frames=50,threshold=.04)
        self.assertEqual(selected,[0,100])

    def test_blank_video_frames_are_excluded_without_deleting_files(self):
        entry = self.dataset.add_image(self.image,dict(kind='video_frame',frame_index=0),'blank_fixture')
        path = self.dataset.image_path(entry)
        self.assertIsNotNone(unusable_frame_reason(self.image))
        removed = archive_unlabeled_uniform_frames(self.dataset)
        self.assertEqual(len(removed),1)
        self.assertTrue(path.is_file())
        self.assertNotIn(entry,self.dataset.entries)
        self.assertEqual(self.dataset.manifest['excluded_images'][0]['image'],entry)

    def test_blank_filter_never_removes_existing_annotations(self):
        entry = self.dataset.add_image(self.image,dict(kind='video_frame',frame_index=0),'blank_fixture')
        self.dataset.save(entry,empty_annotation(entry,self.dataset.schema),None)
        self.assertEqual(archive_unlabeled_uniform_frames(self.dataset),[])

    def test_actual_codec_extraction_native_dimensions_and_repeatability(self):
        path = self.root/'fixture.avi'
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10.,(200,120))
        self.assertTrue(writer.isOpened())
        for i in range(30):
            frame = np.full((120,200,3),30 if i<15 else 210,dtype=np.uint8)
            cv2.rectangle(frame,(20,20),(70,80),(80,160,200),3)
            writer.write(frame)
        writer.release()
        report = extract(self.dataset,path,court_group='video_court',maximum=3,candidates=10,
                         min_gap_seconds=.5,threshold=.04)
        self.assertEqual(len(report['selected_frames']),2)
        count = len(self.dataset.entries)
        again = extract(self.dataset,path,court_group='video_court',maximum=3,candidates=10,
                        min_gap_seconds=.5,threshold=.04)
        self.assertEqual(report['image_ids'],again['image_ids'])
        self.assertEqual(len(self.dataset.entries),count)
        self.assertTrue(all(e['width']==200 and e['height']==120 for e in self.dataset.entries))


if __name__ == '__main__':
    unittest.main()
