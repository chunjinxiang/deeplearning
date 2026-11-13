"""Check the new workflow using synthetic tests and read-only real-image inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import unittest
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from courtvision.court_registration_v2.core import DATA,read_json,write_json,read_image,save_png,digest
from courtvision.court_registration_v2.suggestions import mask_vertices

OUT=ROOT/'outputs/court_registration_v2/phase1'

def notebook_checks():
    notebook=ROOT/'notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb'
    reports=[]
    for name,working in [('project_root',ROOT),('notebook_directory',notebook.parent)]:
        nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb)
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(OUT/'mpl_cache'),IPYTHONDIR=str(OUT/'ipython_cache'))
        client=NotebookClient(nb,km=manager,timeout=120,resources={'metadata':{'path':str(working)}})
        try:client.execute(env=env)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        errors=[o for cell in nb.cells for o in cell.get('outputs',[]) if o['output_type']=='error']
        if errors:raise AssertionError(errors)
        text='\n'.join(o.get('text','') for cell in nb.cells for o in cell.get('outputs',[]) if o['output_type']=='stream')
        assert 'Metric calibration unavailable' in text and 'NON-METRIC diagnostic only' in text
        nbformat.write(nb,OUT/f'executed_{name}.ipynb')
        reports.append(dict(working_directory=str(working),code_cells=sum(c.cell_type=='code' for c in nb.cells),errors=0,metric_setup_correctly_blocked=True))
        print('Notebook passed:',name,flush=True)
    return reports

def gui_checks():
    import tkinter as tk
    from PIL import ImageGrab
    import courtvision.court_registration_v2.gui as gui
    original_data=gui.DATA
    worklist=DATA/'manifests/phase1_worklist.json'
    first=read_json(worklist)['images'][0]
    before=digest(first['path'])
    result={}
    # Test artifacts cannot become real annotations: all GUI writes are redirected.
    with TemporaryDirectory(prefix='gui_fixture_',dir=OUT) as directory:
        gui.DATA=Path(directory)
        write_json(gui.DATA/'suggestions'/f"{first['image_id']}.json",read_json(DATA/'suggestions'/f"{first['image_id']}.json"))
        root=tk.Tk();root.withdraw()
        try:
            app=gui.GeometryApp(root,worklist);root.update()
            key='end_0.paint_baseline.side_0';app.selected.set(key)
            legacy=read_json(first['source_label']);xy=legacy['landmarks'][0]['xy']
            app.viewport.fit(first['width'],first['height'],900,700);app.viewport.zoom(1.4,250,200)
            app.viewport.offset+=np.array([20.,-15.]);screen=app.viewport.screen(xy)
            app.click(SimpleNamespace(x=screen[0],y=screen[1]))
            np.testing.assert_allclose(app.editor.document['features'][key]['pixels'][0],xy,atol=1e-7)
            absent='end_0.paint_freethrow.side_0';app.selected.set(absent);app.state.set('occluded');app.apply_state()
            self_doc=app.editor.document;assert self_doc['features'][absent]['pixels']==[]
            app.selected.set(key);app.state.set('visible');app.confirm();assert app.editor.document['features'][key]['confirmed']
            app.delete();assert app.editor.document['features'][key]['state']=='unannotated'
            app.undo();assert app.editor.document['features'][key]['state']=='visible'
            app.editor.change('end_0.baseline',[[100,100],[400,100]],'visible');app.changed()
            app.editor.change('end_0.threepoint_arc',[[100,120],[150,150],[200,120]],'uncertain');app.changed()
            assert app.save();saved=read_json(app.label)
            assert saved['review_status']=='draft'
            assert read_image(gui.DATA/'previews'/f"{first['image_id']}.png").shape[:2]==(first['height'],first['width'])
            app.load();assert app.editor.document==saved
            # Recover an autosaved unsaved edit from the draft journal.
            app.editor.change(key,[xy],'uncertain');app.changed();app.load()
            assert app.editor.document['features'][key]['state']=='uncertain'
            # Restore display-only suggestions; synthetic line edits never enter the dataset.
            app.editor.document=saved;app.editor.document['features']['end_0.baseline'].update(pixels=[],state='unannotated')
            app.editor.document['features']['end_0.threepoint_arc'].update(pixels=[],state='unannotated')
            app.from_document();app.refresh();root.deiconify();root.lift();root.attributes('-topmost',True)
            root.update();app.fit();root.update();time.sleep(.4)
            bbox=(root.winfo_rootx(),root.winfo_rooty(),root.winfo_rootx()+root.winfo_width(),root.winfo_rooty()+root.winfo_height())
            try:
                ImageGrab.grab(bbox=bbox).save(OUT/'annotation_gui_smoke.png')
                screenshot='captured'
            except OSError as exc:
                # Some Windows automation sessions have no readable desktop.
                # Tk event handlers and saved-preview checks still run normally.
                screenshot='unavailable in this desktop session: '+str(exc)
                app.photo.write(str(OUT/'annotation_canvas_background.png'),format='png')
            # Simulated concurrent writer: save must refuse, with no blocking dialog.
            errors=[];app.alert=lambda exc:errors.append(str(exc))
            altered=read_json(app.label);altered['notes']='external test writer';write_json(app.label,altered)
            assert app.save() is False and any('Another session' in e for e in errors)
            result=dict(native_coordinates_after_zoom_pan=True,undo_delete=True,segments_and_polylines=True,
                occluded_state_preserved=True,save_reload=True,unsaved_draft_resume=True,concurrent_write_rejected=True,
                native_preview_dimensions=True,original_image_unchanged=digest(first['path'])==before,
                real_annotations_written=0,screenshot=screenshot,window_geometry=root.winfo_geometry(),
                fixture_note='All test labels were temporary fixtures, not reviewed ground truth.')
        finally:root.destroy();gui.DATA=original_data
    return result

def real_mask_check():
    """One paired original COCO image/mask, in memory; proposals never become labels."""
    archive=ROOT/'data/court_segmentation_external/court segmentation.v1i.coco-segmentation.zip'
    with zipfile.ZipFile(archive) as z:
        doc=json.loads(z.read('train/_annotations.coco.json'))
        paint_id=next(c['id'] for c in doc['categories'] if c['name']=='Paint')
        annotation=next(a for a in doc['annotations'] if a['category_id']==paint_id and a.get('segmentation') and len(a['segmentation'][0])>=8)
        meta=next(i for i in doc['images'] if i['id']==annotation['image_id'])
        image=cv2.imdecode(np.frombuffer(z.read('train/'+meta['file_name']),np.uint8),cv2.IMREAD_COLOR)
        assert image.shape[:2]==(meta['height'],meta['width'])
        mask=np.zeros(image.shape[:2],np.uint8)
        for polygon in annotation['segmentation']:cv2.fillPoly(mask,[np.round(np.array(polygon).reshape(-1,2)).astype(np.int32)],255)
        proposals=mask_vertices(mask,image.shape,mask_type='filled_paint',foreground_value=255)
        output=image.copy();output[mask>0]=(output[mask>0]*.6+np.array([20,160,90])*.4).astype(np.uint8)
        for i,p in enumerate(proposals):
            xy=tuple(np.round(p['pixels'][0]).astype(int));cv2.circle(output,xy,5,(0,255,255),2)
            cv2.putText(output,f'candidate {i+1}',xy,0,.4,(0,255,255),1)
        save_png(OUT/'mask_proposals_unverified.png',output)
        result=dict(archive=archive.relative_to(ROOT).as_posix(),archive_member='train/'+meta['file_name'],
            category='Paint',mask_type='filled_paint',paired_native_dimensions=True,suggestions=proposals,
            physical_identities_assigned=False,review_status='unverified')
        write_json(OUT/'mask_proposals_unverified.json',result)
        return dict(proposals=len(proposals),paired_dimensions=True,verified_labels_created=0)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests/court_registration_v2'),pattern='test_foundation.py')
    stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    if not tests.wasSuccessful():raise RuntimeError(stream.getvalue())
    notebooks=notebook_checks();gui=gui_checks();mask=real_mask_check()
    protected=read_json(OUT/'protected_originals.json')
    changed=[p for p,h in protected.items() if digest(p)!=h]
    assert not changed
    tracked_diff=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).strip()
    assert not tracked_diff
    write_json(OUT/'verification.json',dict(tests_passed=tests.testsRun,notebook_checks=notebooks,gui=gui,
        mask_check=mask,original_files_checked=len(protected),changed_original_files=changed,
        tracked_git_diff_empty=True,model_training=False,model_inference=False,source_image_copies=0))
    print('All Phase 1 checks passed; original tracked files unchanged.',flush=True)

if __name__=='__main__':main()
