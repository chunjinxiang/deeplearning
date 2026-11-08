"""Exercise real Tk controls on synthetic fixtures, never live annotations."""
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import tkinter as tk
import unittest
import numpy as np
from courtvision.court_registration_v2 import gui as base_gui
from courtvision.court_registration_v2.core import ROOT,DATA,empty_annotation,read_json,write_json,digest,save_png
from tools.annotate_court_geometry import GeometryApp


class AutoNextTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.folder=Path(self.tmp.name)
        image=self.folder/'image.png';save_png(image,np.zeros((600,900,3),np.uint8))
        self.entry=dict(image_id='synthetic_auto_next',path=str(image),width=900,height=600,sha256=digest(image),court_id='synthetic',recording_id='synthetic')
        self.manifest=self.folder/'manifest.json';write_json(self.manifest,{'images':[self.entry]})
        self.data_patch=patch.object(base_gui,'DATA',self.folder);self.data_patch.start()
        self.root=tk.Tk();self.root.withdraw();self.callbacks=[]
        self.root.report_callback_exception=lambda *args:self.callbacks.append(args)
        self.app=GeometryApp(self.root,self.manifest)
        self.app.alert=lambda exc:(_ for _ in ()).throw(AssertionError(str(exc)))
        self.root.update()
        self.app.viewport.fit(900,600,900,600)

    def tearDown(self):
        self.root.destroy();self.data_patch.stop();self.tmp.cleanup()
        self.assertEqual(self.callbacks,[])

    def select(self,key):
        self.app.tree.selection_set(key);self.root.update()
        self.assertEqual(self.app.selected.get(),key)

    def click(self,x=100.,y=150.):
        xy=self.app.viewport.screen([x,y])
        self.app.click(SimpleNamespace(x=xy[0],y=xy[1]));self.root.update()

    def test_keypoint_advances_without_confirming_and_undo_restores_focus(self):
        app=self.app;key=app.selected.get();self.assertTrue(app.auto_next.get())
        self.assertEqual(app.mode_id(),'single_basket')
        self.click(123.25,155.75)
        self.assertEqual(app.selected.get(),'end_0.paint_freethrow.side_0')
        np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[123.25,155.75]])
        self.assertFalse(app.editor.document['features'][key]['confirmed'])
        self.assertFalse(app.editor.document['orientation']['confirmed'])
        self.assertEqual(app.editor.document['review_status'],'draft')
        self.assertEqual(app.next_status.get(),'Next label: '+app.selected.get())
        app.undo();self.root.update()
        self.assertEqual(app.selected.get(),key);self.assertEqual(app.editor.document['features'][key]['state'],'unannotated')
        self.click(150,170);self.assertEqual(app.selected.get(),'end_0.paint_freethrow.side_0')

    def test_skips_confirmed_absent_uncertain_and_disabled(self):
        app=self.app;features=app.editor.document['features']
        features['end_0.paint_freethrow.side_0'].update(state='visible',pixels=[[30,40]],confirmed=True)
        for key,state in [('end_0.boundary_corner.side_0','not_visible'),('end_0.threepoint_junction.side_0','out_of_frame'),
                          ('end_0.paint_baseline.side_1','not_applicable'),('end_0.paint_freethrow.side_1','uncertain')]:
            features[key].update(state=state,reason='synthetic test physical absence')
        app.disabled_labels.add('end_0.boundary_corner.side_1')
        before=deepcopy(features);self.click()
        self.assertEqual(app.selected.get(),'end_0.threepoint_junction.side_1')
        for key,f in before.items():
            if key!='end_0.paint_baseline.side_0':self.assertEqual(features[key],f)

    def test_does_not_overwrite_existing_unconfirmed_geometry(self):
        app=self.app;key='end_0.paint_freethrow.side_0'
        app.editor.document['features'][key].update(state='visible',pixels=[[33.5,77.25]])
        self.click();self.assertEqual(app.selected.get(),'end_0.boundary_corner.side_0')
        self.assertEqual(app.editor.document['features'][key]['pixels'],[[33.5,77.25]])

    def test_segment_advances_only_on_second_click_and_partial_undo(self):
        app=self.app;key='end_0.lane.side_0';self.select(key)
        self.click(100,120);self.assertEqual(app.selected.get(),key);self.assertEqual(len(app.buffer),1)
        app.undo();self.root.update();self.assertEqual(app.buffer,[]);self.assertEqual(app.selected.get(),key)
        self.click(100,120);self.click(300,220)
        self.assertEqual(app.selected.get(),'end_0.threepoint_straight.side_0')
        np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[100,120],[300,220]])
        app.undo();self.root.update();self.assertEqual(app.selected.get(),key)
        self.assertEqual(app.editor.document['features'][key]['pixels'],[])

    def test_polyline_waits_for_enter_and_stops_at_last_arc(self):
        app=self.app;key='end_0.threepoint_arc';self.select(key)
        self.click(100,100);app.finish();self.assertEqual(app.selected.get(),key);self.assertEqual(len(app.buffer),1)
        self.click(150,150);self.click(200,110)
        self.assertEqual(app.editor.document['features'][key]['state'],'unannotated')
        self.assertEqual(len(app.buffer),3)
        app.finish();self.root.update()
        np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[100,100],[150,150],[200,110]])
        self.assertEqual(app.selected.get(),key);self.assertIn('No next',app.next_status.get())
        before=deepcopy(app.editor.document);self.click(250,120)
        self.assertEqual(app.buffer,[]);self.assertEqual(app.editor.document,before)
        self.assertEqual(app.editor.document['features']['end_1.threepoint_arc']['state'],'unannotated')

    def test_final_keypoint_no_wrap_or_group_jump_even_in_full_schema(self):
        app=self.app;app.mode.set('Full schema (advanced)');app.metadata_edit();self.root.update()
        key='end_0.threepoint_junction.side_1';self.select(key);self.click(280,200)
        self.assertEqual(app.selected.get(),key);self.assertIn('No next',app.next_status.get())
        pixels=deepcopy(app.editor.document['features'][key]['pixels']);self.click(500,400)
        self.assertEqual(app.editor.document['features'][key]['pixels'],pixels)
        self.assertEqual(app.editor.document['features']['end_1.paint_baseline.side_0']['state'],'unannotated')
        self.assertEqual(app.editor.document['features']['end_0.lane.side_0']['state'],'unannotated')

    def test_final_segment_stops_and_toggle_allows_manual_correction(self):
        app=self.app;key='sideline.side_1';self.select(key)
        self.click(100,100);self.click(400,120)
        self.assertEqual(app.selected.get(),key);self.assertIn('No next',app.next_status.get())
        before=deepcopy(app.editor.document);self.click(200,200)
        self.assertEqual(app.editor.document,before);self.assertEqual(app.buffer,[])
        app.auto_next_checkbox.invoke();self.click(200,200);self.click(500,210)
        np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[200,200],[500,210]])

    def test_toggle_off_correct_delete_and_preserve_native_coordinates(self):
        app=self.app;key=app.selected.get();app.auto_next_checkbox.invoke();self.assertFalse(app.auto_next.get())
        app.viewport.zoom(1.6,200,220);app.viewport.offset+=np.array([19.,-13.])
        self.click(220.5,210.25);self.assertEqual(app.selected.get(),key)
        self.click(230.75,215.5);np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[230.75,215.5]])
        app.delete();self.root.update();self.assertEqual(app.selected.get(),key);self.assertEqual(app.editor.document['features'][key]['state'],'unannotated')
        app.undo();self.root.update();np.testing.assert_allclose(app.editor.document['features'][key]['pixels'],[[230.75,215.5]])

    def test_save_reload_selection_preference_and_completed_group_guard(self):
        app=self.app;self.click();next_key=app.selected.get();self.assertTrue(app.save())
        expected=deepcopy(app.editor.document);app.load();self.root.update()
        self.assertEqual(app.editor.document,expected);self.assertEqual(app.selected.get(),next_key);self.assertTrue(app.auto_next.get())
        app.auto_next_checkbox.invoke();self.assertTrue(app.save());app.load();self.root.update();self.assertFalse(app.auto_next.get())
        app.auto_next_checkbox.invoke();self.select('end_0.threepoint_junction.side_1');self.click(400,300)
        self.assertTrue(app.save());app.load();self.root.update();before=deepcopy(app.editor.document);self.click(450,350)
        self.assertEqual(app.editor.document,before);self.assertIn('Group finished',app.next_status.get())

    def test_manual_suggestion_and_confirmation_do_not_auto_apply_next_suggestion(self):
        app=self.app;key=app.selected.get()
        app.proposals=[dict(kind='point',pixels=[[66,88]],state='uncertain',origin='synthetic suggestion')]
        app.refresh_suggestions();app.suggest.selection_set(0);app.apply_suggestion();self.root.update()
        self.assertEqual(app.selected.get(),key);self.assertFalse(app.editor.document['features'][key]['confirmed'])
        self.assertEqual(app.editor.document['features']['end_0.paint_freethrow.side_0']['state'],'unannotated')

    def test_apply_absence_advances_but_does_not_confirm(self):
        app=self.app;key=app.selected.get();app.state.set('out_of_frame');app.apply_state();self.root.update()
        self.assertEqual(app.selected.get(),'end_0.paint_freethrow.side_0');self.assertEqual(app.state.get(),'visible')
        self.assertFalse(app.editor.document['features'][key]['confirmed']);self.assertEqual(app.editor.document['features'][key]['pixels'],[])

    def test_unsaved_edit_does_not_advance(self):
        key=self.app.selected.get()
        with patch.object(self.app,'write_draft',side_effect=ValueError('synthetic conflicting writer')):self.click()
        self.assertEqual(self.app.selected.get(),key);self.assertIn('paused',self.app.next_status.get())

    def test_disabled_selected_label_does_not_accept_click(self):
        key=self.app.selected.get();self.app.editor.document['features'][key]['enabled']=False
        before=deepcopy(self.app.editor.document);self.click()
        self.assertEqual(self.app.editor.document,before);self.assertIn('disabled',self.app.next_status.get())


@unittest.skipUnless((ROOT/'outputs/court_registration_v2/auto_next/pilot_draft_before_correction.json').exists(),
                     'One-off pilot correction artifact is not installed; GUI tests use synthetic fixtures.')
class PilotCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        file=ROOT/'outputs/court_registration_v2/auto_next/prepare_pilot_correction.py'
        spec=importlib.util.spec_from_file_location('pilot_correction_artifact',file)
        cls.repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.repair)

    def test_exact_three_moves_and_no_other_label_changes(self):
        payload=read_json(self.repair.OUT/'pilot_draft_before_correction.json');before=deepcopy(payload)
        candidate=self.repair.corrected_payload(payload);self.assertEqual(payload,before)
        old=payload['document'];new=candidate['document'];moves=self.repair.MOVES
        for source,target in moves.items():
            self.assertEqual(new['features'][target],old['features'][source])
            self.assertEqual(new['features'][source],old['features'][target])
        for key in old['features']:
            if key not in moves and key not in moves.values():self.assertEqual(new['features'][key],old['features'][key])
        self.assertEqual(new['review_status'],'draft');self.assertFalse(new['orientation']['confirmed'])
        self.assertFalse(any(f['confirmed'] for f in new['features'].values()))
        # Do not assert against the live draft: the user is expected to keep
        # labeling it after this one-off repair. The run report checks its hash.

    def test_conflicting_destination_aborts_without_changing_payload(self):
        payload=read_json(self.repair.OUT/'pilot_draft_before_correction.json')
        key=next(iter(self.repair.MOVES.values()))
        payload['document']['features'][key].update(state='uncertain',pixels=[[42.,73.]])
        before=deepcopy(payload)
        with self.assertRaisesRegex(ValueError,'Conflicting destination'):self.repair.corrected_payload(payload)
        self.assertEqual(payload,before)

if __name__=='__main__':unittest.main()
