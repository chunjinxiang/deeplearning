"""Half-court scope, safe correction and original-pixel GUI regression tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import tkinter as tk
import numpy as np
from courtvision.court_registration_v2.core import (DATA,FEATURES,CONVENTION,read_json,write_json,
    read_image,save_png,digest,empty_annotation,validate,Editor,template,project)
from courtvision.court_registration_v2.half_court import (feature_groups,feature_help,view_settings,
    side_swap_candidate,backup_before_correction,half_court_template,calibrate_half_court,MODES)

class HalfCourtTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
        p=self.folder/'image.png';save_png(p,np.zeros((600,900,3),np.uint8))
        self.entry=dict(image_id='test',path=str(p),sha256=digest(p),width=900,height=600,court_id='synthetic',recording_id='synthetic')
        self.doc=empty_annotation(self.entry)

    def ready(self,end='end_0'):
        doc=deepcopy(self.doc);base=template('FIBA_2024');view=half_court_template(base,end)
        H=np.array([[30,2,120],[1,12,80],[.002,.003,1.]])
        for key,xy in view['points'].items():
            doc['features'][key]=dict(state='visible',pixels=project([xy],H).tolist(),confirmed=True,origin='synthetic_test_only')
        doc.update(review_status='verified',reviewer='synthetic',marking_convention=CONVENTION)
        doc['orientation']=dict(visible_end=end,confirmed=True,end_0_anchor='synthetic y=0',side_0_anchor='synthetic x=0')
        doc['view']['selected_end']=end
        doc['court']=dict(standard='FIBA_2024',dimensions_status='verified',dimensions_m=base['dimensions_m'],evidence='synthetic test only')
        return doc,base,H

    def test_default_filter_keeps_complete_schema_and_context(self):
        self.assertEqual(view_settings(self.doc)['mode'],'single_basket')
        self.assertEqual(len(self.doc['features']),40)
        for end in ('end_0','end_1'):
            groups=feature_groups(selected_end=end);keys=sum(groups.values(),[])
            self.assertEqual([len(groups[g]) for g in groups],[8,8,1,2])
            self.assertTrue(all(k.startswith((end+'.','sideline.')) for k in keys))
            self.assertTrue(all(not FEATURES[k]['planar'] for k in groups['Optional Context']))
        self.assertEqual(set(sum(feature_groups('full_court').values(),[])),set(FEATURES))
        for key in FEATURES:self.assertTrue(feature_help(key))

    def test_legacy_roundtrip_without_migration(self):
        old=deepcopy(self.doc);old.pop('view');old.pop('venue')
        old['orientation']['visible_end']='end_1'
        validate(old);self.assertEqual(view_settings(old)['selected_end'],'end_1')
        p=self.folder/'old.json';write_json(p,old);self.assertEqual(read_json(p),old)

    def test_absence_semantics_and_full_court_basket(self):
        editor=Editor(self.doc);key='end_0.paint_baseline.side_0'
        for state in ('not_visible','out_of_frame','uncertain','unannotated','occluded'):
            editor.change(key,[],state);validate(editor.document)
        with self.assertRaisesRegex(ValueError,'physical reason'):editor.change(key,[],'not_applicable')
        editor.change(key,[],'not_applicable',reason='Measured venue lacks this marking')
        self.assertEqual(editor.document['features'][key]['pixels'],[])
        with self.assertRaises(ValueError):editor.change(key,[[4,5]],'not_applicable',reason='absent')
        editor.document['venue']=dict(layout='full_court',evidence='Synthetic venue inspection')
        with self.assertRaisesRegex(ValueError,'another basket'):editor.change('end_1.hoop_center',[],'not_applicable',reason='outside image')
        editor.change('end_1.hoop_center',[],'out_of_frame')
        for layout in ('physical_half_court','full_court'):
            doc=deepcopy(self.doc);doc['venue']=dict(layout=layout,evidence='Manual venue inspection');validate(doc)
            self.assertEqual(doc['features']['end_1.hoop_center']['state'],'unannotated')

    def test_side_swap_retains_both_occupied_records_and_clears_review(self):
        doc,_,_=self.ready()
        before=deepcopy(doc)
        candidate=side_swap_candidate(doc,end_0_anchor='basket',side_0_anchor='foreground physical side')
        self.assertEqual(doc,before)
        for key in FEATURES:
            other=key[:-1]+('1' if key.endswith('0') else '0') if key.endswith(('.side_0','.side_1')) else key
            self.assertEqual(candidate['features'][key]['pixels'],doc['features'][other]['pixels'])
            if key!=other:self.assertFalse(candidate['features'][key]['confirmed'])
        self.assertEqual(candidate['review_status'],'draft');self.assertFalse(candidate['orientation']['confirmed'])
        again=side_swap_candidate(candidate,end_0_anchor='basket',side_0_anchor='other side')
        for key in FEATURES:self.assertEqual(again['features'][key]['pixels'],doc['features'][key]['pixels'])

    def test_byte_exact_backup_and_non_overwrite(self):
        p=self.folder/'drafts/x.json';write_json(p,{'document':self.doc});before=p.read_bytes()
        backup=backup_before_correction(self.doc,[p],self.folder/'history')
        self.assertEqual((backup/'drafts/x.json').read_bytes(),before)
        self.assertEqual(p.read_bytes(),before)
        second=backup_before_correction(self.doc,[p],self.folder/'history');self.assertNotEqual(backup,second)

    def test_both_selected_end_templates_and_calibration(self):
        for end in ('end_0','end_1'):
            doc,base,H=self.ready(end)
            result,view=calibrate_half_court(doc,base,end)
            self.assertEqual(len(result['ids']),8)
            self.assertTrue(all(k.startswith(end+'.') for k in result['ids']))
            self.assertEqual(view['points'],{k:v for k,v in base['points'].items() if k.startswith(end+'.')})
            self.assertFalse(any(k.startswith(('center','end_1' if end=='end_0' else 'end_0')) for k in view['curves']))
            self.assertLess(result['max_inlier_error_px'],1e-3)
        self.assertEqual(half_court_template(template('unknown'))['points'],{})

    def test_guard_unknown_orientation_dimensions_wrong_end_and_three_points(self):
        doc,base,_=self.ready()
        for field,value in [('review_status','draft')]:
            bad=deepcopy(doc);bad[field]=value
            with self.assertRaises(ValueError):calibrate_half_court(bad,base)
        for section,key,value in [('orientation','confirmed',False),('court','dimensions_status','unverified')]:
            bad=deepcopy(doc);bad[section][key]=value
            with self.assertRaises(ValueError):calibrate_half_court(bad,base)
        with self.assertRaises(ValueError):calibrate_half_court(doc,base,'end_1')
        unknown=deepcopy(doc);unknown['court']=dict(standard='unknown',dimensions_status='unverified',dimensions_m=None,evidence='')
        with self.assertRaisesRegex(ValueError,'physical dimensions'):calibrate_half_court(unknown,template('unknown'))
        keys=list(half_court_template(base)['points'])
        for key in keys[3:]:doc['features'][key].update(state='unannotated',pixels=[],confirmed=False)
        with self.assertRaises(ValueError):calibrate_half_court(doc,base)

    def test_independent_line_conflict_rejected(self):
        doc,base,_=self.ready()
        doc['features']['end_0.baseline']=dict(state='visible',pixels=[[40,500],[600,500]],confirmed=True,origin='synthetic_conflict')
        with self.assertRaisesRegex(ValueError,'disagrees'):calibrate_half_court(doc,base)

    def test_projection_horizon_outside_paint_rejected(self):
        doc,base,_=self.ready()
        # Observed paint points are finite, but the horizon y=10 crosses the reference view.
        H=np.array([[8,0,100],[0,8,100],[0,-.1,1.]])
        for key,f in doc['features'].items():
            if f['state']=='visible':
                if '.paint_' in key:f['pixels']=project([base['points'][key]],H).tolist()
                else:f.update(state='unannotated',pixels=[],confirmed=False)
        with self.assertRaisesRegex(ValueError,'horizon'):calibrate_half_court(doc,base)

    def test_real_pilot_draft_unchanged_and_gui_save_load_swap_conflicts(self):
        import courtvision.court_registration_v2.gui as gui
        entry=read_json(DATA/'manifests/phase2_pilot_img3110.json')['images'][0]
        original=DATA/'drafts'/f"{entry['image_id']}.json"
        before=digest(original);image_before=digest(entry['path'])
        with patch.object(gui,'DATA',self.folder):
            draft=self.folder/'drafts'/original.name;draft.parent.mkdir();draft.write_bytes(original.read_bytes())
            root=tk.Tk();root.withdraw()
            try:
                app=gui.GeometryApp(root,DATA/'manifests/phase2_pilot_img3110.json')
                def fail_alert(exc):raise AssertionError(str(exc))
                app.alert=fail_alert;root.update()
                self.assertEqual(len(app.shown_keys),19)
                features=deepcopy(app.editor.document['features'])
                app.basket.set('end_1');app.metadata_edit();root.update()
                self.assertEqual(app.editor.document['features'],features)
                self.assertTrue(all(k.startswith(('end_1.','sideline.')) for k in app.shown_keys))
                app.basket.set('end_0');app.metadata_edit();root.update()
                # A populated hidden end and non-planar context must survive scope filtering.
                app.editor.change('end_1.paint_baseline.side_1',[[50.,60.]],'uncertain')
                app.editor.change('end_0.hoop_center',[[1120.,440.]],'uncertain');app.changed()
                features=deepcopy(app.editor.document['features'])
                # Existing draft, including unused opposite-end IDs, survives save/load.
                self.assertTrue(app.save());app.load();self.assertEqual(app.editor.document['features'],features)
                app.end_anchor.set('dark-blue padded basket');app.side_anchor.set('pilot foreground physical side')
                with patch.object(gui.messagebox,'askyesno',return_value=True):app.swap_sides()
                self.assertFalse(app.editor.document['orientation']['confirmed'])
                self.assertEqual(app.editor.document['features']['end_0.paint_baseline.side_1']['pixels'],features['end_0.paint_baseline.side_0']['pixels'])
                self.assertTrue(list((self.folder/'history').glob('side_correction_*/drafts/*.json')))
                app.undo();self.assertEqual(app.editor.document['features'],features)
                # Zoom / pan / click preserve original pixel coordinates on the real image.
                app.selected.set('end_0.paint_freethrow.side_1');app.state.set('visible')
                xy=np.array([2594.6,1551.6]);app.viewport.fit(entry['width'],entry['height'],900,700)
                app.viewport.zoom(1.7,220,190);app.viewport.offset+=np.array([27.,-15.])
                q=app.viewport.screen(xy);app.click(SimpleNamespace(x=q[0],y=q[1]))
                np.testing.assert_allclose(app.editor.document['features'][app.selected.get()]['pixels'][0],xy,atol=1e-8)
                self.assertTrue(app.save());app.load()
                self.assertEqual(read_image(self.folder/'previews'/original.with_suffix('.png').name).shape[:2],(2160,3840))
                # An unrelated writer's draft must not be overwritten by Save or correction.
                write_json(app.draft,{'external':'writer'});other=app.draft.read_bytes();messages=[];app.alert=lambda exc:messages.append(str(exc))
                self.assertFalse(app.save());self.assertIn('Another session',messages[-1]);self.assertEqual(app.draft.read_bytes(),other)
                app.swap_sides();self.assertEqual(app.draft.read_bytes(),other)
            finally:root.destroy()
        self.assertEqual(digest(original),before);self.assertEqual(digest(entry['path']),image_before)

if __name__=='__main__':unittest.main()
