"""Phase 1 contracts only: no training, model downloads or legacy edits."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
from courtvision.court_registration_v2.core import (FEATURES,CONVENTION,template,empty_annotation,
    validate,Editor,fit_homography,project,calibrate,digest,save_png,write_json,read_json,point_line_residuals)
from courtvision.court_registration_v2.gui import Viewport
from courtvision.court_registration_v2.suggestions import mask_vertices,flow_points

class FoundationTests(unittest.TestCase):
    def fixture(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        p=Path(tmp.name)/'synthetic.png';save_png(p,np.zeros((600,900,3),np.uint8))
        entry=dict(image_id='synthetic',path=str(p),sha256=digest(p),width=900,height=600,court_id='synthetic_court',recording_id='synthetic')
        doc=empty_annotation(entry);t=template('FIBA_2024')
        H=np.array([[30,2,120],[1,12,80],[.002,.003,1.]])
        for key,xy in t['points'].items():
            doc['features'][key]=dict(state='visible',pixels=project([xy],H).tolist(),confirmed=True,origin='synthetic_test_fixture')
        doc.update(review_status='verified',reviewer='synthetic unit test',marking_convention=CONVENTION)
        doc['orientation']=dict(confirmed=True,visible_end='both',end_0_anchor='synthetic origin',side_0_anchor='synthetic x=0')
        doc['court']=dict(standard=t['template_id'],dimensions_status='verified',evidence='synthetic geometry; no real court claim',dimensions_m=t['dimensions_m'])
        return doc,t,H

    def test_official_templates_and_unknown(self):
        f=template('FIBA_2024');n=template('NBA_2025_26')
        self.assertEqual(f['dimensions_m']['width'],15.)
        self.assertAlmostEqual(n['dimensions_m']['length'],28.6512)
        self.assertAlmostEqual(n['dimensions_m']['lane_width'],4.8768)
        self.assertEqual(len(f['points']),18)
        self.assertEqual(template('unknown')['points'],{})
        self.assertFalse(template('unknown')['dimensions_verified'])
        for t in [f,n]:
            np.testing.assert_allclose(t['curves']['end_0.threepoint_arc'][0],t['points']['end_0.threepoint_junction.side_1'])
            np.testing.assert_allclose(t['curves']['end_0.threepoint_arc'][-1],t['points']['end_0.threepoint_junction.side_0'])

    def test_custom_dimensions_require_explicit_evidence(self):
        with self.assertRaises(ValueError):template('custom')
        d=template('FIBA_2024')['dimensions_m'];d['width']=15.2
        self.assertEqual(template('custom',dimensions=d,evidence='test fixture only')['dimensions_m']['width'],15.2)
        d['lane_width']=20
        with self.assertRaises(ValueError):template('custom',dimensions=d,evidence='test')

    def test_partial_and_absence_states_roundtrip(self):
        doc,_,_=self.fixture();doc=empty_annotation(doc['image'])
        for key,state in zip(list(FEATURES)[:3],['occluded','out_of_frame','uncertain']):doc['features'][key]['state']=state
        validate(doc,check_image=True)
        p=Path(doc['image']['path']).with_suffix('.json');write_json(p,doc)
        self.assertEqual(read_json(p),doc)
        doc['features'][next(iter(FEATURES))]['pixels']=[[0,0]]
        with self.assertRaises(ValueError):validate(doc)

    def test_invalid_pixels_ids_and_duplicate_json_rejected(self):
        doc,_,_=self.fixture();key=next(iter(FEATURES))
        for point in [[-1,2],[901,2],[np.nan,2]]:
            d=deepcopy(doc);d['features'][key]['pixels']=[point]
            with self.assertRaises(ValueError):validate(d)
        d=deepcopy(doc);d['features']['bad_id']=d['features'][key]
        with self.assertRaises(ValueError):validate(d)
        p=Path(doc['image']['path']).with_suffix('.json');p.write_text('{"a":1,"a":2}')
        with self.assertRaises(ValueError):read_json(p)

    def test_suggestions_cannot_become_verified_implicitly(self):
        doc,_,_=self.fixture();editor=Editor(doc);key=next(iter(FEATURES))
        old=deepcopy(editor.document)
        editor.change(key,[[20,30]],origin='proposal')
        self.assertFalse(editor.document['features'][key]['confirmed'])
        self.assertEqual(editor.document['review_status'],'draft')
        editor.document['review_status']='verified'
        with self.assertRaises(ValueError):validate(editor.document)
        editor.undo();self.assertEqual(editor.document,old)

    def test_viewport_native_coordinates_after_zoom_pan(self):
        v=Viewport();v.fit(3840,2160,800,600);p=np.array([1269.,1563.])
        v.zoom(2.1,327,229);v.offset+=np.array([-89,112])
        np.testing.assert_allclose(v.native(*v.screen(p)),p,atol=1e-9)

    def test_multilandmark_homography_and_context_exclusion(self):
        doc,t,H=self.fixture();doc['features']['end_0.hoop_center']=dict(state='visible',pixels=[[500,50]],confirmed=True,origin='synthetic')
        result=calibrate(doc,t)
        self.assertEqual(result['total_points'],18);self.assertEqual(result['inlier_count'],18)
        self.assertLess(result['max_inlier_error_px'],.001)
        self.assertNotIn('end_0.hoop_center',result['ids'])
        np.testing.assert_allclose(project([[7,10]],result['H_court_to_image']),project([[7,10]],H),atol=.001)

    def test_reject_unverified_dimension_orientation_and_image(self):
        doc,t,_=self.fixture()
        for mutate in [lambda d:d['court'].update(dimensions_status='unverified'),
            lambda d:d['orientation'].update(confirmed=False),lambda d:d.update(marking_convention='unknown'),
            lambda d:d['image'].update(sha256='bad'),lambda d:d['court'].update(dimensions_m=None)]:
            d=deepcopy(doc);mutate(d)
            with self.assertRaises(ValueError):calibrate(d,t)
        bad=deepcopy(t);bad['points']['end_0.paint_baseline.side_0'][0]+=1
        with self.assertRaises(ValueError):calibrate(doc,bad)

    def test_ransac_rejects_outlier_and_flags_minimal_fit(self):
        doc,t,_=self.fixture();keys=list(t['points']);src=np.array([t['points'][k] for k in keys]);dst=np.array([doc['features'][k]['pixels'][0] for k in keys])
        dst[0]=[40,540]
        result=fit_homography(src,dst,image_size=(900,600))
        self.assertFalse(result['inliers'][0]);self.assertEqual(result['inlier_count'],17)
        idx=[0,1,8,9]
        # Use four physically non-collinear boundary corners instead.
        keys=[f'end_{end}.boundary_corner.side_{side}' for end,side in [(0,0),(0,1),(1,0),(1,1)]]
        r=fit_homography([t['points'][k] for k in keys],[doc['features'][k]['pixels'][0] for k in keys],image_size=(900,600))
        self.assertEqual(r['quality'],'minimal_four_point_fit')

    def test_bad_geometry_rejected(self):
        for src,dst in [([[0,0],[1,0],[2,0],[3,0]],[[10,10],[20,20],[30,30],[40,40]]),
            ([[0,0],[0,0],[1,1],[0,1]],[[10,10],[10,10],[100,100],[10,100]]),
            ([[0,0],[1,0],[2,0],[0,1]],[[10,10],[100,10],[190,10],[10,100]])]:
            with self.assertRaises(ValueError):fit_homography(src,dst,image_size=(300,200))

    def test_separate_line_residual(self):
        doc,t,H=self.fixture();key='end_0.baseline'
        doc['features'][key]=dict(state='visible',pixels=project(t['curves'][key],H).tolist(),confirmed=True,origin='synthetic')
        result=calibrate(doc,t);r=point_line_residuals(doc,t,result)
        self.assertLess(r[key]['max_px'],.001)

    def test_mask_types_and_boundary_clipping(self):
        mask=np.zeros((120,160),np.uint8);mask[20:100,30:140]=255
        proposals=mask_vertices(mask,(120,160,3),mask_type='filled_paint',foreground_value=255)
        self.assertEqual(len(proposals),4);self.assertTrue(all(not p['confirmed'] for p in proposals))
        with self.assertRaises(ValueError):mask_vertices(mask,(120,160,3),mask_type='explicit_lines',foreground_value=255)
        with self.assertRaises(ValueError):mask_vertices(mask,(60,80,3),mask_type='filled_paint',foreground_value=255)

    def test_optical_flow_is_proposal_only(self):
        rng=np.random.default_rng(3);im=np.repeat(rng.integers(0,255,(160,200,1),dtype=np.uint8),3,2)
        shifted=cv2.warpAffine(im,np.float32([[1,0,2],[0,1,1]]),(200,160))
        points=[[60,60],[110,70],[80,110]]
        suggestions=flow_points(im,shifted,points,same_recording=True)
        self.assertEqual(len(suggestions),3)
        for s in suggestions:
            np.testing.assert_allclose(s['pixels'][0],np.array(points[s['source_point_index']])+[2,1],atol=.3)
            self.assertFalse(s['confirmed']);self.assertEqual(s['state'],'uncertain')
        with self.assertRaises(ValueError):flow_points(im,shifted,points,same_recording=False)

if __name__=='__main__':unittest.main()
