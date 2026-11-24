"""Same-origin camera endpoints. Model loading and inference run off the event loop."""
from pathlib import Path
import json,hashlib
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from .service import DashboardLiveService, LiveError

DEMO = Path(__file__).resolve().parents[2] / 'live-demo'


def install_live_routes(api, service=None):
    service = service or DashboardLiveService()
    api.state.live_service = service

    @api.get('/live-assets/{name}')
    def asset(name: str):
        if name not in {'camera.js','session.js','frame-buffer.js'}:
            return JSONResponse({'error':'Missing resource'},status_code=404)
        return FileResponse(DEMO/name,media_type='text/javascript',headers={'Cache-Control':'no-store'})

    @api.get('/api/live/sample.mp4')
    def sample():
        path=DEMO/'assets/sample.mp4'
        if not path.is_file():
            return JSONResponse({'error':'Practice sample is not packaged.'},status_code=404)
        return FileResponse(path,media_type='video/mp4')

    @api.get('/api/live/court-sample')
    def court_sample():
        draft=json.loads((Path(__file__).with_name('sample_court.json')).read_text())
        if hashlib.sha256((DEMO/'assets/sample.mp4').read_bytes()).hexdigest()!=draft['sample_sha256']:
            return JSONResponse({'error':'Sample changed; mark the current corners yourself.'},status_code=409)
        return draft

    @api.get('/api/live/profiles')
    def profiles():
        return {'profiles':service.reference_store.list()}

    @api.get('/api/live/scorers')
    def scorers():
        # The form scorer choices and whether this machine has each one's frozen fit and mapping.
        from .form import scorer_status, DEFAULT_SCORER
        return {'scorers':scorer_status(),'default':DEFAULT_SCORER}

    @api.post('/api/live/{action}')
    async def live(action: str, request: Request):
        # Preserve the loopback, same-origin boundary of the standalone demo.
        expected=f'{request.url.scheme}://{request.headers.get("host","")}'
        if request.headers.get('origin',expected) != expected:
            return JSONResponse({'error':'Use the local dashboard address.'},status_code=403)
        try:
            if action == 'start':
                pose=request.headers.get('x-pose','off')
                if pose not in {'on','off'}:raise LiveError(400,'Invalid pose preview option.')
                body=bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body)>4096:raise LiveError(413,'Feedback settings too large.')
                try:options=json.loads(body) if body else {}
                except ValueError:raise LiveError(400,'Invalid feedback settings.')
                # Older/mixed pages could omit the checkbox and silently start
                # in court mode. Require an explicit, independently echoed choice
                # before loading models or replacing an existing session.
                requested_room=request.headers.get('x-room-recovery')
                if requested_room not in {'on','off'} or not isinstance(options,dict) or 'room_recovery' not in options:
                    raise LiveError(409,'This dashboard page is out of date or omitted the room setting. Reload the updated dashboard; no new session was started.')
                if type(options['room_recovery']) is not bool:
                    raise LiveError(400,'Invalid room recovery option.')
                if options['room_recovery'] != (requested_room=='on'):
                    raise LiveError(409,'Room recovery settings disagree. Reload the dashboard and select the mode again; no new session was started.')
                result=await run_in_threadpool(service.start,request.headers.get('x-model','gru'),pose=='on',options)
            elif action == 'stop':
                result=await run_in_threadpool(service.stop,request.headers.get('x-session'))
            elif action == 'profile':
                body=bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body)>4096:raise LiveError(413,'Too many reference selections.')
                try:ids=json.loads(body)
                except ValueError:raise LiveError(400,'Invalid reference selection.')
                result=await run_in_threadpool(service.save_reference_profile,request.headers.get('x-session'),ids)
            elif action in {'court','regions'}:
                body=bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body)>4096:raise LiveError(413,'Calibration request too large.')
                try:options=json.loads(body)
                except ValueError:raise LiveError(400,'Invalid calibration request.')
                handler=service.calibrate_court if action=='court' else service.select_regions
                result=await run_in_threadpool(handler,request.headers.get('x-session'),options)
            elif action == 'shooter':
                try:
                    frame_id=int(request.headers.get('x-pose-frame',''))
                    value=request.headers.get('x-person','')
                    person=None if value=='clear' else int(value)
                except ValueError:raise LiveError(400,'Invalid person or selection frame.')
                result=await run_in_threadpool(service.select_shooter,request.headers.get('x-session'),frame_id,person)
            elif action == 'frame':
                payload=bytearray()
                async for chunk in request.stream():
                    payload.extend(chunk)
                    if len(payload)>3_000_000:
                        raise LiveError(413,'Camera frame is too large.')
                result=await run_in_threadpool(service.frame,request.headers.get('x-session'),
                                              request.headers.get('x-time'),bytes(payload))
            else:
                raise LiveError(404,'Unknown live endpoint.')
            return JSONResponse(result,headers={'Cache-Control':'no-store'})
        except LiveError as error:
            return JSONResponse({'error':str(error)},status_code=error.status)
        except Exception as error:
            print(f'Live session failed: {error}',flush=True)
            return JSONResponse({'error':'Could not complete the live request. Check Terminal and retry Stop.'},status_code=500)

    return service
