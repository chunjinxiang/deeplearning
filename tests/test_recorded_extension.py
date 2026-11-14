"""Coverage and reference-leakage checks for the full recorded extension."""
import unittest
import pandas as pd
from integration.extend_recorded import exclude_overlapping_references, ROOT, OUT, read


class RecordedExtensionTests(unittest.TestCase):
    def test_query_never_uses_an_overlapping_reference(self):
        references=pd.DataFrame([
            dict(shot_uid='earlier',start_frame=1,end_frame=9),
            dict(shot_uid='self',start_frame=10,end_frame=20),
            dict(shot_uid='overlap',start_frame=19,end_frame=23),
            dict(shot_uid='later',start_frame=31,end_frame=40)])
        selected=exclude_overlapping_references(references,dict(start_frame=10,end_frame=30))
        self.assertEqual(selected.shot_uid.tolist(),['earlier','later'])

    def test_all_shots_checked_and_original_six_preserved(self):
        old=read(ROOT/'integration/results/combined_recorded_v1.json')
        new=read(ROOT/'integration/results/combined_recorded_v2.json')
        self.assertEqual(new['records'][:6],old['records'][:6])
        self.assertEqual([r['shooting'] for r in new['records']],[r['shooting'] for r in old['records']])
        self.assertEqual(len(new['records']),44)
        for row in new['records']:
            self.assertNotEqual(row['pose']['status'],'not_processed')
            self.assertNotEqual(row['court']['status'],'not_processed')
            if row['court']['xy'] is not None:
                self.assertIsNotNone(row['shooter']['release_frame'])
                self.assertIsNotNone(row['shooter']['track_id'])

    def test_saved_reference_ids_exclude_query_overlaps(self):
        selection=read(OUT/'pose_selection.json')
        queries={q['shot_uid']:q for q in selection['queries']}
        poses=read(OUT/'pose_sidecar.json')
        refs=pd.read_csv(ROOT/'data/pose/shot_index.csv').set_index('shot_uid')
        for row in poses['events'][6:]:
            q=queries[row['shot_id']]
            for uid in row['reference_uids']:
                reference=refs.loc[uid]
                self.assertTrue(reference.end_frame < q['start_frame'] or reference.start_frame > q['end_frame'])

    def test_late_restart_preserves_prior_evidence(self):
        old=read(ROOT/'integration/results/combined_recorded_v2.json')
        new=read(ROOT/'integration/results/combined_recorded_v3.json')
        self.assertEqual(new['records'][:41],old['records'][:41])
        for before,after in zip(old['records'],new['records']):
            self.assertEqual(before['shooting'],after['shooting'])
            self.assertEqual(before['pose'],after['pose'])
        self.assertEqual(set(new['court_run_scopes']),{'all_frames_042','all_frames_043','all_frames_044'})

    def test_restart_does_not_substitute_suppressed_raw_footpoint(self):
        import json
        new=read(ROOT/'integration/results/combined_recorded_v3.json')
        report=read(OUT/'court_restart_9120/report.json')
        self.assertEqual(report['processing']['status'],'completed')
        self.assertEqual(report['processing']['registration_accepted_frames'],672)
        for row in new['records'][41:43]:
            self.assertEqual(row['court']['status'],'mapped_extrapolated')
            self.assertIsNotNone(row['court']['xy'])
        last=new['records'][43]
        self.assertIsNotNone(last['shooter']['track_id'])
        with (ROOT/report['frames_path']).open() as stream:
            frame=next(row for row in map(json.loads,stream) if row['frame_index']==last['shooter']['release_frame'])
        player=next(p for p in frame['players'] if p['association']['id']==last['shooter']['track_id'])
        self.assertIsNotNone(player['court_xy'])  # Raw projection exists but is not accepted.
        self.assertEqual(player['position_estimate']['status'],'suppressed')
        self.assertIn('abrupt_footpoint_change',player['position_estimate']['reasons'])
        self.assertIsNone(last['court']['xy'])
        self.assertEqual(last['court']['status'],'unavailable')


if __name__=='__main__':unittest.main()
