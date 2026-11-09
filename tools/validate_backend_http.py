"""Actual localhost HTTP validation; no TestClient, backend edits or training.

Starts and stops its own Uvicorn process. Uses authorized Court A and an explicitly
synthetic camera-cut fixture. All request/response evidence goes under --output.
"""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import cv2
import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['paint_baseline.side_0', 'paint_baseline.side_1',
         'paint_freethrow.side_0', 'paint_freethrow.side_1']


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


class HTTPRun:
    def __init__(self, output, base):
        self.output, self.base = output, base
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.calls, self.checks = [], []
        (output/'http').mkdir()

    def check(self, name, condition, details=None):
        self.checks.append(dict(name=name, passed=bool(condition), details=details))
        write(self.output/'checks.json', self.checks)
        if not condition:
            raise AssertionError(name+': '+str(details))

    def request(self, name, method, route, body=None, expected=200, raw=None, headers=None):
        index = len(self.calls)+1
        filename = f'{index:03d}_{name}'
        content = raw if raw is not None else (None if body is None else json.dumps(body, allow_nan=False).encode())
        fields = dict(headers or {})
        if body is not None: fields['Content-Type'] = 'application/json'
        request = urllib.request.Request(self.base+route, content, fields, method=method)
        record = dict(name=name, method=method, route=route, request_body=body, request_headers=fields)
        if raw is not None:
            record['binary_request'] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), fixture='synthetic_cut.avi')
        write(self.output/'http'/(filename+'_request.json'), record)
        started = time.perf_counter()
        try:
            response = self.opener.open(request, timeout=120)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            data = response.read(); status = response.status
            response_headers = dict(response.headers.items())
        try: value = json.loads(data)
        except (ValueError, UnicodeError): value = data.decode('utf-8', errors='replace')
        write(self.output/'http'/(filename+'_response.json'), value)
        self.calls.append(dict(record, status=status, elapsed_seconds=time.perf_counter()-started,
            response_headers=response_headers, response_file='http/'+filename+'_response.json',
            request_file='http/'+filename+'_request.json'))
        write(self.output/'http_index.json', self.calls)
        if status != expected:
            raise AssertionError(f'{name}: HTTP {status}, expected {expected}: {value}')
        return value

    def poll(self, sid, label):
        deadline = time.monotonic()+240
        while time.monotonic()<deadline:
            response = self.request(label+'_progress', 'GET', '/sessions/'+sid)
            run = response['processing']
            print(label, run['status'], run.get('processed_frames'), flush=True)
            if run['status'] not in {'queued', 'processing'}: return run
            time.sleep(2)
        raise TimeoutError(label+' exceeded 240 seconds')


def run_tests(run):
    output = run.output
    health = run.request('health', 'GET', '/health')
    run.check('real_http_service_ready', health['status']=='ok')
    openapi = run.request('openapi', 'GET', '/openapi.json')
    expected_routes = ['/sessions','/sessions/{session_id}','/sessions/{session_id}/frames/{frame_index}',
        '/sessions/{session_id}/calibration/preview','/sessions/{session_id}/calibration/confirm',
        '/sessions/{session_id}/process','/sessions/{session_id}/results/{frame_index}',
        '/sessions/{session_id}/calibrations','/sessions/{session_id}/calibrations/{calibration_id}/load']
    run.check('documented_routes_present', all(p in openapi['paths'] for p in expected_routes))
    schema = run.request('frame_result_schema', 'GET', '/schemas/frame-result')
    validator = jsonschema.Draft202012Validator(schema)
    run.request('browser_cors_preflight', 'OPTIONS', '/sessions', headers={
        'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST',
        'Access-Control-Request-Headers':'content-type'})
    run.check('browser_cors_allowed', run.calls[-1]['response_headers'].get('access-control-allow-origin')=='http://localhost:5173')

    anchor_path = ROOT/'data/court_registration_v2/annotations/img_7e6dd54e9e1526bb877c.json'
    anchor = json.loads(anchor_path.read_text())
    previous = json.loads((ROOT/'outputs/backend_mvp_20261110/demo/requests.json').read_text())
    preview_body = previous['preview']
    permission = json.loads((ROOT/'data/court_registration_v2/provenance/court_a_user_attestation_20261109.json').read_text())
    run.check('reviewed_authorized_fixture', anchor['review_status']=='reviewed' and bool(anchor['reviewer'])
              and anchor['orientation']['confirmed'] and permission['usage_status']=='cleared')
    for name, point in preview_body['four_points'].items():
        saved = anchor['features']['end_0.'+name]
        run.check('anchor_matches_'+name, saved['confirmed'] and saved['state']=='visible'
                  and saved['pixels']==[[point['x'],point['y']]])
    session = run.request('create_court_a_session', 'POST', '/sessions', {'video_source':'IMG_3110.MOV'}, 201)
    sid = session['session_id']; prefix='/sessions/'+sid
    run.check('source_hash_and_detector', session['video']['video_sha256']==anchor['image']['source']['video_sha256']
              and session['detector_configured'])
    frame = run.request('calibration_frame', 'GET', prefix+'/frames/0?max_width=1280')
    image = frame['image']; blob=base64.b64decode(image['base64'])
    (output/'calibration_frame.jpg').write_bytes(blob)
    decoded=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
    run.check('native_and_preview_dimensions', image['original_width']==3840 and image['original_height']==2160
              and decoded.shape[:2]==(720,1280) and image['display_to_original']['scale_x']==3.)
    # Pixel-center roundtrip through CSS contain with deliberate letterbox offsets.
    original=np.array([[p['x'],p['y']] for p in preview_body['four_points'].values()])
    content_origin=np.array([20.,50.]);content_size=np.array([960.,540.]);native_size=np.array([3840.,2160.])
    css=content_origin+(original+.5)*content_size/native_size
    roundtrip=(css-content_origin)*native_size/content_size-.5
    run.check('documented_css_native_roundtrip', np.max(abs(original-roundtrip))<1e-9)
    response=run.request('unconfirmed_processing_rejected','POST',prefix+'/process',{'end_frame':150},409)
    run.check('confirmation_enforced', response['error']['code']=='calibration_not_confirmed')
    for label,kind,status in [('outside_coordinate','outside',400),('degenerate_quad','degenerate',400),
                              ('wrong_landmark_name','name',400),('uncertain_corner','visibility',422)]:
        bad=deepcopy(preview_body)
        if kind=='outside': bad['four_points'][NAMES[0]]['x']=-50
        if kind=='degenerate': bad['four_points'][NAMES[0]]=deepcopy(bad['four_points'][NAMES[1]])
        if kind=='name': bad['four_points']['unknown']=bad['four_points'].pop(NAMES[0])
        if kind=='visibility': bad['four_points'][NAMES[0]]['visibility']='uncertain'
        response=run.request(label,'POST',prefix+'/calibration/preview',bad,status)
        run.check(label+'_contract', response['error']['code'] in {'invalid_request','invalid_calibration'})
    preview=run.request('calibration_preview','POST',prefix+'/calibration/preview',preview_body)
    (output/'calibration_overlay.jpg').write_bytes(base64.b64decode(preview['overlay_image']['base64']))
    run.check('preview_does_not_activate_mapping', preview['confirmation_required'] and preview['status']=='preview_pending')
    run.request('false_confirmation_rejected','POST',prefix+'/calibration/confirm',dict(
        preview_id=preview['preview_id'],reviewer='HTTP smoke test fixture',orientation_confirmed=False),409)
    confirmed=run.request('confirm_calibration','POST',prefix+'/calibration/confirm',dict(
        preview_id=preview['preview_id'],reviewer=anchor['reviewer']+' (existing fixture, HTTP smoke test)',orientation_confirmed=True))
    run.check('explicit_confirmation_activated', confirmed['status']=='confirmed')
    saved=run.request('save_calibration','POST',prefix+'/calibrations')
    run.request('start_real_detection','POST',prefix+'/process',{'end_frame':150},202)
    run.request('busy_recalibration_rejected','POST',prefix+'/calibration/preview',preview_body,409)
    result=run.poll(sid,'court_a')
    run.check('complete_selected_range', result['status']=='completed' and result['processed_frames']==151
              and result['registration_rejected_frames']==0)
    rows=[]
    for index in range(151):
        row=run.request(f'court_a_frame_{index:03d}','GET',prefix+f'/results/{index}')
        validator.validate(row);rows.append(row)
    write(output/'court_a_frame_results.json', rows)
    run.check('all_real_frame_schemas', len(rows)==151)
    run.check('real_local_detector_not_fixtures', all(r['detection']['source']=='local_yolo' and r['detection']['status']=='available' for r in rows))
    run.check('no_fabricated_stable_ids', all(p['player_id'] is None for r in rows for p in r['players']))
    run.request('unprocessed_frame_not_fabricated','GET',prefix+'/results/151',expected=409)
    loaded=run.request('load_saved_calibration','POST',prefix+'/calibrations/'+saved['calibration_id']+'/load')
    run.check('load_requires_new_confirmation', loaded['confirmation_required'])
    run.request('loaded_not_yet_confirmed','POST',prefix+'/process',{'end_frame':0},409)

    # Actual upload and HTTP failure/reinitialization on synthetic pixels only.
    rng=np.random.default_rng(121);texture=rng.integers(40,210,(240,320,3),dtype=np.uint8)
    synthetic_path=output/'synthetic_cut.avi'
    writer=cv2.VideoWriter(str(synthetic_path),cv2.VideoWriter_fourcc(*'MJPG'),25.,(320,240))
    if not writer.isOpened(): raise RuntimeError('Synthetic fixture encoder unavailable')
    for im in [texture,np.zeros_like(texture),texture,texture]: writer.write(im)
    writer.release()
    upload=run.request('upload_synthetic_fixture','POST','/videos?filename=synthetic_cut.avi',
        expected=201,raw=synthetic_path.read_bytes(),headers={'Content-Type':'application/octet-stream'})
    fixture=run.request('create_fixture_session','POST','/sessions',{'video_source':upload['video_source']},201)
    fprefix='/sessions/'+fixture['session_id']
    points={name:dict(x=x,y=y,visibility='visible') for name,(x,y) in zip(NAMES,[(80,65),(240,65),(80,170),(240,170)])}
    body=dict(frame_index=0,four_points=points,orientation=dict(visible_end='end_0',end_anchor='synthetic end',side_0_anchor='synthetic side 0',side_1_anchor='synthetic side 1'))
    fp=run.request('fixture_preview','POST',fprefix+'/calibration/preview',body)
    run.request('fixture_confirm','POST',fprefix+'/calibration/confirm',dict(preview_id=fp['preview_id'],reviewer='synthetic fixture',orientation_confirmed=True))
    fixture_detections=[dict(xyxy=[140,85,180,117.5],confidence=.9,player_id='fixture_inside'),
        dict(xyxy=[140,140,180,190],confidence=.9,player_id='fixture_extrapolated'),
        dict(xyxy=[140,85,180,117.5],confidence=.1,player_id='fixture_rejected')]
    run.request('fixture_cut_processing','POST',fprefix+'/process',dict(end_frame=3,
        external_detections={str(i):fixture_detections for i in range(4)},detection_source='fixture'),202)
    cut_run=run.poll(fixture['session_id'],'synthetic_cut')
    run.check('cut_requires_reinitialization', cut_run['status']=='reinitialization_required' and cut_run['processed_frames']==2)
    valid=run.request('fixture_valid_states','GET',fprefix+'/results/0');validator.validate(valid)
    run.check('mapped_extrapolated_rejected_distinguishable', [p['mapping_status'] for p in valid['players']]==['mapped','mapped_extrapolated','rejected'])
    cut=run.request('fixture_rejected_frame','GET',fprefix+'/results/1');validator.validate(cut)
    run.check('no_stale_mapping_on_cut', cut['registration']['status']=='rejected' and cut['registration']['reinitialization_required']
              and cut['registration']['H_image_to_local'] is None and all(p['court_xy'] is None for p in cut['players']))
    run.request('no_post_cut_results','GET',fprefix+'/results/2',expected=409)
    body['frame_index']=2
    fp=run.request('explicit_reinitialization_preview','POST',fprefix+'/calibration/preview',body)
    run.request('explicit_reinitialization_confirm','POST',fprefix+'/calibration/confirm',dict(preview_id=fp['preview_id'],reviewer='synthetic fixture',orientation_confirmed=True))
    run.request('resume_after_confirmation','POST',fprefix+'/process',dict(end_frame=3,external_detections={'2':fixture_detections,'3':fixture_detections},detection_source='fixture'),202)
    resumed=run.poll(fixture['session_id'],'reinitialized')
    run.check('reinitialized_new_range_complete', resumed['status']=='completed' and resumed['processed_frames']==2 and resumed['requested_range']==[2,3])
    recovered=run.request('reinitialized_frame_result','GET',fprefix+'/results/3');validator.validate(recovered)
    run.check('new_calibration_id_after_reinitialization', recovered['calibration_id']!=cut['calibration_id'] and recovered['registration']['valid'])
    run.request('previous_run_not_current','GET',fprefix+'/results/0',expected=409)
    run.request('wrong_source_saved_calibration','POST',fprefix+'/calibrations/'+saved['calibration_id']+'/load',expected=409)
    write(output/'state_examples.json',dict(real_extrapolated=rows[0],real_rejected=rows[43],
        fixture_mapping_states=valid,fixture_registration_failure=cut,fixture_failed_run=cut_run,fixture_reinitialized=recovered))
    write(output/'summary.json',dict(status='PASS',checks=len(run.checks),passed=sum(x['passed'] for x in run.checks),
        failed=sum(not x['passed'] for x in run.checks),http_requests=len(run.calls),base_url=run.base,
        real_session=sid,real_run=result,synthetic_failure_run=cut_run,synthetic_reinitialization_run=resumed,
        browser_cors_checked=True,actual_tcp_http=True,testclient_used=False,backend_modified=False))
    write(output/'calibration_request.json',preview_body)
    print('PASS:',len(run.checks),'checks;',len(run.calls),'actual HTTP requests',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'http').exists(): raise ValueError('Use a fresh output folder; preserve earlier evidence.')
    # Only bind a new localhost port; never stop or attach to somebody else's server.
    with socket.socket() as check: check.bind(('127.0.0.1',args.port))
    python=ROOT/'outputs/backend_mvp_20261110/runtime/Scripts/python.exe'
    if not python.is_file(): raise RuntimeError('Existing isolated HTTP runtime unavailable; install requirements-backend.txt first.')
    env=os.environ.copy()
    env.update(COURTVISION_BACKEND_STORAGE=str(output/'server_storage'),
        COURTVISION_PLAYER_WEIGHTS=str(ROOT/'notebooks/analytics/yolo11n.pt'),
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    command=[str(python),'-B','-m','uvicorn','courtvision.backend.http_api:create_app','--factory',
             '--host','127.0.0.1','--port',str(args.port),'--workers','1','--no-use-colors']
    run=HTTPRun(output,f'http://127.0.0.1:{args.port}')
    log=(output/'server.log').open('wb')
    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    write(output/'server_launch.json',dict(command=command,pid=process.pid,host='127.0.0.1',port=args.port,
        storage=env['COURTVISION_BACKEND_STORAGE'],weights=env['COURTVISION_PLAYER_WEIGHTS']))
    try:
        for _ in range(60):
            if process.poll() is not None: raise RuntimeError('Server exited; inspect server.log')
            try:
                with run.opener.open(run.base+'/health',timeout=1) as response:
                    if response.status==200: break
            except (OSError,urllib.error.URLError): pass
            time.sleep(1)
        else: raise TimeoutError('Server did not become ready in 60 seconds')
        run_tests(run)
    finally:
        # Only the child created above is stopped. No existing processes are touched.
        if process.poll() is None: process.terminate()
        process.wait(timeout=15);log.close()
        write(output/'server_stopped.json',dict(pid=process.pid,stopped=True,exit_code=process.returncode))


if __name__=='__main__':main()
