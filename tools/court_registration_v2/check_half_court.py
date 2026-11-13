"""Validate isolated v2 half-court changes without touching source annotations."""
from pathlib import Path
import sys
import os
import io
import unittest
import subprocess
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from courtvision.court_registration_v2.core import read_json,write_json,digest
OUT=ROOT/'outputs/court_registration_v2/half_court'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=read_json(OUT/'protected_files.json')
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests/court_registration_v2'),pattern='test_*.py')
    stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    if not tests.wasSuccessful():raise AssertionError(stream.getvalue())
    print('Tests passed:',tests.testsRun,flush=True)
    notebook=ROOT/'notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb'
    checks=[]
    for name,working in [('project_root',ROOT),('notebook_directory',notebook.parent)]:
        nb=nbformat.read(notebook,as_version=4);nbformat.validate(nb)
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(OUT/'mpl_cache'),IPYTHONDIR=str(OUT/'ipython_cache'))
        client=NotebookClient(nb,km=manager,timeout=120,resources={'metadata':{'path':str(working)}})
        try:client.execute(env=env)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        text='\n'.join(o.get('text','') for cell in nb.cells for o in cell.get('outputs',[]) if o['output_type']=='stream')
        assert 'Metric calibration unavailable' in text and 'No homography computed' in text
        assert 'Selected-end metric points: 0' in text
        nbformat.write(nb,OUT/f'executed_{name}.ipynb')
        checks.append(dict(working_directory=str(working),code_cells=sum(c.cell_type=='code' for c in nb.cells),errors=0,unknown_dimension_and_draft_setup_blocked=True))
        print('Notebook passed:',name,flush=True)
    changed=[p for p,h in protected.items() if digest(p)!=h]
    assert not changed,changed
    modifications=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    allowed=('courtvision/court_registration_v2/','docs/court_registration_v2/',
             'notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb','tools/court_registration_v2/','tests/court_registration_v2/')
    assert all(p.startswith(allowed) for p in modifications),modifications
    write_json(OUT/'verification.json',dict(tests_passed=tests.testsRun,notebooks=checks,
        protected_file_count=len(protected),protected_files_changed=changed,modified_tracked_files=modifications,
        gui='Real Tk controls tested on a temporary copy of the native pilot draft; source image and draft hashes unchanged.',
        training=False,actual_pilot_labels_corrected=False,orientation_automatically_verified=False))
    print('Protected files unchanged:',len(protected),flush=True)

if __name__=='__main__':main()
