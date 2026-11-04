"""Input-policy checks; no GPU or outcome labels required."""
from pathlib import Path
import copy
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
from app.shooting.analyze_video import prepare_records, track_attempts

ROOT = Path(__file__).resolve().parents[1]


class ShootingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(image_size=[3840,2160], fps=30, frames=600, video='example.mp4')
        self.events = [dict(shot_id='a', start_frame=100, end_frame=160, outcome='made', reason='crossing')]
        self.obs = [dict(frame=100, hoop=[500,400,600,440])]
        self.det = pd.DataFrame([dict(frame=110,label='ball',confidence=.9,x1=520,y1=300,x2=540,y2=320)])

    def test_geometric_outcome_and_end_frame_do_not_choose_input(self):
        expected = prepare_records(self.events,self.obs,self.det,self.meta)
        changed = copy.deepcopy(self.events)
        changed[0].update(outcome='missed',end_frame=599,reason='something_else')
        self.assertEqual(expected,prepare_records(changed,self.obs,self.det,self.meta))
        self.assertEqual((expected[0]['start'],expected[0]['end']),(85,190))

    def test_missing_hoop_and_prompt_are_retained(self):
        no_hoop = prepare_records(self.events,[],self.det,self.meta)
        self.assertEqual(len(no_hoop),1)
        self.assertEqual(no_hoop[0]['input_status'],'no_hoop')
        no_prompt = prepare_records(self.events,self.obs,self.det.iloc[:0],self.meta)
        self.assertEqual(no_prompt[0]['input_status'],'no_prompt')
        self.assertIsNotNone(no_prompt[0]['hoop'])

    def test_unknown_cache_resumes_and_rejects_corruption(self):
        record = prepare_records(self.events,[],self.det,self.meta)
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            self.assertEqual(track_attempts(None,record,output,None),0)
            p = output/'attempts/0000/positions.csv'
            values = pd.read_csv(p)
            self.assertTrue(values[['x','y']].isna().all().all())
            self.assertEqual(len(values),106)
            self.assertEqual(track_attempts(None,record,output,None),1)
            p.write_text(p.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'cache changed'):
                track_attempts(None,record,output,None)

    def test_zero_proposals_is_valid(self):
        self.assertEqual(prepare_records([],self.obs,self.det,self.meta),[])

    def test_same_21_automatic_windows_and_prompts_as_verified_pilot(self):
        base = ROOT/'outputs/automatic_gru_pilot_v1/base_detection'
        if not base.exists():
            self.skipTest('Local pilot cache required.')
        actual = prepare_records(pd.read_csv(base/'shots.csv').to_dict('records'),
            json.loads((base/'observations.json').read_text()),pd.read_csv(next(base.glob('*_detections.csv'))),
            json.loads((base/'metadata.json').read_text()))
        expected = json.loads((ROOT/'data/automatic_gru_pilot_v1/records.json').read_text())
        self.assertEqual(len(actual),21)
        for before,after in zip(expected,actual):
            for key in ['shot_id','proposal_frame','start','end','crop','hoop','seed_frame','seed_box','seed_confidence']:
                self.assertEqual(before[key],after[key],key)


if __name__ == '__main__':
    unittest.main()
