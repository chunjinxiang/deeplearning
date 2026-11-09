"""Recording separation and input immutability in the isolated diagnostic."""
from copy import deepcopy
import unittest

from tools.court_registration_v2.run_court_a_augmented_holdout import partition, check_match, ORDER, COURT_A, HOLDOUT_ID


class AugmentedHoldoutTests(unittest.TestCase):
    def fixture(self):
        recordings = ['IMG_3110.MOV', 'all(angle2) (2).MOV', 'IMG_3110.MOV', 'IMG_3110.MOV', 'random.MOV']
        rows = [dict(image_id=i, court_group=COURT_A, split='train', image_sha256=i,
                     targets=dict(xy=[[1, 2]], coordinate_mask=[True])) for i in ORDER]
        entries = [dict(image_id=i, recording_id=r, frame_index=n,
                        source=dict(video_sha256='sha_'+r)) for n, (i, r) in enumerate(zip(ORDER, recordings))]
        return rows, entries

    def test_exact_recording_holdout_and_no_input_mutation(self):
        rows, entries = self.fixture(); before = deepcopy((rows, entries))
        train, holdout = partition(rows, entries)
        self.assertEqual(len(train), 4)
        self.assertEqual([r['image_id'] for r in holdout], [HOLDOUT_ID])
        self.assertEqual(holdout[0]['split'], 'diagnostic_holdout')
        self.assertTrue(all(r['split'] == 'train' for r in train))
        self.assertEqual((rows, entries), before)

    def test_stock_or_nontraining_row_rejected(self):
        for key, value in [('court_group', 'stock'), ('split', 'validation')]:
            rows, entries = self.fixture(); rows[0][key] = value
            with self.assertRaisesRegex(ValueError, 'Only original Court A'):
                partition(rows, entries)

    def test_hash_alias_across_recordings_rejected(self):
        rows, entries = self.fixture()
        entries[0]['source']['video_sha256'] = entries[-1]['source']['video_sha256']
        with self.assertRaisesRegex(ValueError, 'overlap'): partition(rows, entries)

    def test_extra_or_missing_input_rejected(self):
        rows, entries = self.fixture()
        for changed in [rows[:-1], rows+[deepcopy(rows[0])]]:
            with self.assertRaisesRegex(ValueError, 'exactly the five'): partition(changed, entries)

    def test_wrong_holdout_source_rejected(self):
        rows, entries = self.fixture(); entries[-1]['recording_id'] = 'test5.mp4'
        with self.assertRaisesRegex(ValueError, 'Unexpected diagnostic holdout'): partition(rows, entries)


class MatchedControlTests(unittest.TestCase):
    def fixture(self):
        reference = dict(purpose='augmented', epochs=40, seed=42, learning_rate=.001,
                         augmentation=dict(enabled=True, translation_fraction=.03))
        control = deepcopy(reference)
        control.update(purpose='control', augmentation=dict(reference['augmentation'], enabled=False))
        return reference, control, dict(train=['a', 'b', 'c', 'd'], diagnostic_holdout=['e'])

    def test_only_augmentation_enabled_may_change(self):
        reference, control, manifest = self.fixture()
        self.assertTrue(check_match(control, manifest, reference, manifest)['configuration_match'])
        for key, value in [('seed', 7), ('learning_rate', .01), ('epochs', 39)]:
            modified = deepcopy(control); modified[key] = value
            with self.assertRaises(ValueError): check_match(modified, manifest, reference, manifest)

    def test_data_order_and_holdout_selection_must_match(self):
        reference, control, manifest = self.fixture()
        changed = deepcopy(manifest); changed['train'].reverse()
        with self.assertRaisesRegex(ValueError, 'inputs, ordering'):
            check_match(control, changed, reference, manifest)

    def test_augmentation_ranges_cannot_change_with_enablement(self):
        reference, control, manifest = self.fixture()
        control['augmentation']['translation_fraction'] = .02
        with self.assertRaisesRegex(ValueError, 'Only augmentation'):
            check_match(control, manifest, reference, manifest)


if __name__ == '__main__':
    unittest.main()
