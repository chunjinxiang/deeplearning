"""Focused integration regressions, preserving logs and asset-blocked failures."""
import json
import os
from pathlib import Path
import subprocess
import sys
from courtvision.uploads.storage import ROOT, write


def main():
    out=ROOT/'outputs/upload_validation'
    out.mkdir(exist_ok=True)
    env=dict(os.environ,YOLO_CONFIG_DIR=str(out/'ultralytics'),MPLCONFIGDIR=str(out/'matplotlib'))
    modules=['test_upload_workflow','test_upload_evaluation','test_recorded_app','test_recorded_pose_overlay',
             'test_dashboard_live','test_live_session','test_live_matching','test_live_pose','test_live_form',
             'test_live_court','test_live_regions','test_live_form_panel']
    results=[]
    for module in modules:
        command=[sys.executable,'-m','unittest','discover','-s','tests','-p',module+'.py','-v']
        run=subprocess.run(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        (out/(module+'.log')).write_text(run.stdout,encoding='utf-8')
        import re
        count=re.search(r'Ran (\d+) tests?',run.stdout)
        results.append(dict(suite=module,tests=int(count[1]) if count else None,passed=run.returncode==0,
                            log=str((out/(module+'.log')).relative_to(ROOT))))
        print(module,results[-1]['tests'],'PASS' if run.returncode==0 else 'FAIL / inspect log',flush=True)
    js=[str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('*.js') if p.name.startswith(('test_recorded_','test_live_','test_dashboard_live','test_frame_buffer','test_upload_'))]
    run=subprocess.run(['node','--test',*js],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    (out/'javascript.log').write_text(run.stdout,encoding='utf-8')
    write(out/'test_report.json',dict(python=results,javascript_passed=run.returncode==0,javascript_log='outputs/upload_validation/javascript.log'))
    print('JavaScript', 'PASS' if run.returncode==0 else 'FAIL',flush=True)
    raise SystemExit(0 if run.returncode==0 and all(r['passed'] for r in results) else 1)


if __name__=='__main__':main()
