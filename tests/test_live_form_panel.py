"""Enrolment boundary, asset diagnostics and pose status contract."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from app.live.form import ReferenceStore,LiveFormFeedback,FrozenFormRuntime
from test_dashboard_live import DashboardLiveTests

class PanelContractTests(unittest.TestCase):
    def test_nine_references_rejected_ten_accepted_and_legacy_not_modified(self):
        with tempfile.TemporaryDirectory() as folder:
            store=ReferenceStore(folder);refs=np.ones((10,48,17,3))
            with self.assertRaisesRegex(ValueError,'10–20'):store.save('Player','right',refs[:9],{})
            info=store.save('Player','right',refs,{},key='valid')
            self.assertEqual(store.load('valid','camera')[0]['count'],10)
            p=Path(folder)/'legacy';np.savez_compressed(p.with_suffix('.npz'),references=refs[:9])
            info.update(id='legacy',count=9,sha256=hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest())
            p.with_suffix('.json').write_text(json.dumps(info));before=p.with_suffix('.npz').read_bytes()
            with self.assertRaisesRegex(ValueError,'legacy: profile needs 10'):store.load('legacy','camera')
            self.assertEqual(before,p.with_suffix('.npz').read_bytes())

    def test_enrolment_candidate_is_positive_status_and_count_updates(self):
        f=LiveFormFeedback(True,runtime=SimpleNamespace(build=lambda _:object()))
        event=dict(id=1,start_seconds=0,end_seconds=3)
        with patch('app.live.form.sequence_for_event',return_value=dict(status='associated_estimate',window=np.ones((48,17,3)),release_seconds=1,reason='Matched')):
            result=f.snapshot([event],closed=True)
        self.assertEqual(result['min_references'],10);self.assertEqual(result['usable_references'],1)
        row=result['events'][0];self.assertTrue(row['eligible_reference']);self.assertIsNone(row['card'])
        self.assertIn('Usable reference candidate',row['pose_reason'])
        self.assertEqual(f.snapshot([],closed=True)['usable_references'],0)

    def test_missing_and_changed_assets_name_file_and_cause(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'app/live').mkdir(parents=True)
            (root/'app/live/form_assets.json').write_text(json.dumps({'frozen.json':hashlib.sha256(b'expected').hexdigest()}))
            with patch('app.live.form.ROOT',root):
                with self.assertRaisesRegex(ValueError,'Missing frozen form asset: frozen.json'):FrozenFormRuntime()
                (root/'frozen.json').write_text('changed')
                with self.assertRaisesRegex(ValueError,'Changed frozen form asset: frozen.json.*line-ending'):FrozenFormRuntime()

class PanelApiTests(DashboardLiveTests):
    def test_warning_visible_without_disabling_shooting_and_stop(self):
        self.service.form_loader=lambda _:SimpleNamespace(build=lambda _:object())
        self.service.pose_loader=lambda _:SimpleNamespace(predict=lambda _:[])
        with patch('app.pose.environment.warning',return_value='Environment differs: example package version.'):
            r=self.client.post('/api/live/start',json=dict(enabled=True,name='Player',hand='right'))
        self.assertEqual(r.status_code,200);v=r.json();self.assertEqual(v['feedback']['min_references'],10)
        self.assertIn('example package',v['feedback']['environment_warning'])
        self.assertEqual(self.frame(v['token']).status_code,200)
        result=self.stop(v['token']);self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()['pending'],0)
        self.assertIn('example package',result.json()['feedback']['environment_warning'])
        rejected=self.client.post('/api/live/profile',headers={'X-Session':v['token']},json=list(range(9)))
        self.assertEqual(rejected.status_code,400);self.assertIn('10–20',rejected.json()['error'])

for name in list(DashboardLiveTests.__dict__):
    if name.startswith('test_'):setattr(PanelApiTests,name,None)
del DashboardLiveTests
