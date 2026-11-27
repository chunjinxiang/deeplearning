"""Bounded same-origin uploads and saved-run endpoints; no arbitrary paths."""
import base64
import json
import threading
from pathlib import Path
from urllib.parse import unquote
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from courtvision.uploads.storage import Store, read, sha
from courtvision.uploads.settings import check_corners, validate
from .jobs import Jobs

MAX_BYTES = 4 * 1024 ** 3


def install_upload_routes(api, device='auto', store=None, jobs=None):
    store = store or Store()
    api.state.upload_jobs = jobs
    manager_lock = threading.Lock()
    verified_media = {}

    def manager():
        # Models/process manager are never started just to open recorded review.
        with manager_lock:
            if api.state.upload_jobs is None:
                try:
                    api.state.upload_jobs = Jobs(store)
                except ValueError as exc:
                    raise HTTPException(409, str(exc))
        return api.state.upload_jobs

    def path(kind, key):
        try:
            folder = store.path(kind, key)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        if not (folder / 'manifest.json').is_file():
            raise HTTPException(404, 'Upload or run not found.')
        return folder

    def origin(request):
        expected = f'{request.url.scheme}://{request.headers.get("host", "")}'
        if request.headers.get('origin', expected) != expected:
            raise HTTPException(403, 'Use the local dashboard address.')

    async def body(request):
        origin(request)
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 16384:
                raise HTTPException(413, 'Settings are too large.')
        try:
            return json.loads(raw)
        except ValueError:
            raise HTTPException(400, 'Invalid JSON settings.')

    def verified(run, name):
        info = read(run / 'manifest.json')
        if info['state'] != 'completed':
            raise HTTPException(409, 'This run has no completed results.')
        if sha(run / 'checksums.json') != info['checksums_sha256']:
            raise HTTPException(409, 'Result integrity manifest changed.')
        checksums = read(run / 'checksums.json')
        if name not in checksums or not (run / name).is_file() or sha(run / name) != checksums[name]:
            raise HTTPException(409, 'Saved result evidence changed; create a new analysis run.')
        return run / name

    @api.post('/api/uploads')
    async def upload(request: Request):
        origin(request)
        name = unquote(request.headers.get('x-filename', '')).replace('\\', '/').rsplit('/', 1)[-1]
        extension = Path(name).suffix.lower()
        if extension not in {'.mp4', '.mov'} or len(name) > 240:
            raise HTTPException(400, 'Choose an MP4 or MOV file.')
        manager()  # Recover interrupted jobs before registering this new upload.
        folder = store.create('uploads', name=name, state='receiving', source_file='original' + extension)
        size = 0
        try:
            with (folder / ('original' + extension)).open('xb') as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError('Video exceeds the 4 GiB upload limit. Export a shorter recording.')
                    stream.write(chunk)
            if not size:
                raise ValueError('The upload is empty. Choose a video file.')
            digest = await run_in_threadpool(sha, folder / ('original' + extension))
            store.status(folder, 'received', bytes=size, source_sha256=digest)
            manager().submit('uploads', folder.name)
        except Exception as exc:
            store.status(folder, 'failed', error=str(exc) or 'Upload interrupted. Select the file again.')
            raise HTTPException(400, str(exc) or 'Upload interrupted.')
        return read(folder / 'manifest.json')

    @api.get('/api/uploads')
    def uploads():
        manager()
        return store.list('uploads')

    @api.get('/api/uploads/{key}')
    def upload_status(key: str):
        return read(path('uploads', key) / 'manifest.json')

    @api.get('/api/uploads/{key}/media')
    def media(key: str):
        folder = path('uploads', key)
        info = read(folder / 'manifest.json')
        if info['state'] != 'ready':
            raise HTTPException(409, 'Wait for the preview to finish preparing.')
        stat = (folder / 'playback.mp4').stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        if verified_media.get(key) != signature:
            if sha(folder / 'playback.mp4') != info['media']['playback_sha256']:
                raise HTTPException(409, 'Playback video changed; upload the original again.')
            verified_media[key] = signature
        return FileResponse(folder / 'playback.mp4', media_type='video/mp4')

    @api.get('/api/uploads/{key}/frame')
    def setup_frame(key: str, seconds: float = 0):
        import cv2
        from courtvision.uploads.media import frame_at
        folder = path('uploads', key)
        info = read(folder / 'manifest.json')
        if info['state'] != 'ready':
            raise HTTPException(409, 'Wait for the preview to finish preparing.')
        try:
            row = frame_at(folder / info['source_file'], seconds)
            jpeg = cv2.imencode('.jpg', row.pop('image'))[1].tobytes()
            return dict(row, jpeg=base64.b64encode(jpeg).decode('ascii'))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @api.post('/api/uploads/{key}/cancel')
    async def cancel_upload(key: str, request: Request):
        origin(request)
        path('uploads', key)
        return await run_in_threadpool(manager().cancel, 'uploads', key)

    @api.post('/api/uploads/{key}/calibration')
    async def calibration(key: str, request: Request):
        options = await body(request)
        info = read(path('uploads', key) / 'manifest.json')
        if info['state'] != 'ready':
            raise HTTPException(409, 'Wait for the prepared preview.')
        try:
            # Only the corners are checked here; the full setup is validated when the analysis starts.
            from app.live.court import outline
            fit = check_corners(options.get('corners') if isinstance(options, dict) else None, info['media'])
            return dict(corners=options['corners'], outline=outline(fit['fit']['H_court_to_image']),
                        status='Check the dashed grid sits on the painted key, then confirm the four corners.')
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))

    @api.get('/api/upload-runs')
    def runs():
        manager()
        return store.list('runs')

    @api.post('/api/upload-runs')
    async def start_run(request: Request):
        options = await body(request)
        if not isinstance(options, dict):
            raise HTTPException(400, 'Specify upload and settings.')
        upload = read(path('uploads', options.get('upload_id', '')) / 'manifest.json')
        if upload['state'] != 'ready':
            raise HTTPException(409, 'Finish preparing the video first.')
        try:
            settings = validate(options.get('settings'), upload['media'])
            if settings.get('profile_id'):
                from courtvision.uploads.profiles import load_compatible
                await run_in_threadpool(load_compatible, store, settings, upload['source_sha256'])
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, str(exc))
        manager()
        folder = store.create('runs', state='created', upload_id=upload['id'], settings=settings, device=device)
        manager().submit('runs', folder.name)
        return read(folder / 'manifest.json')

    @api.get('/api/upload-runs/{key}')
    def status(key: str):
        return read(path('runs', key) / 'manifest.json')

    @api.post('/api/upload-runs/{key}/cancel')
    async def cancel_run(key: str, request: Request):
        origin(request)
        path('runs', key)
        return await run_in_threadpool(manager().cancel, 'runs', key)

    @api.get('/api/upload-runs/{key}/results')
    def results(key: str):
        folder = path('runs', key)
        result = read(verified(folder, 'results.json'))
        result.update(snapshot_name=f'Upload run {key}', snapshot_sha256=sha(folder / 'results.json'))
        return result

    @api.get('/api/upload-runs/{key}/pose/{shot_id}')
    def pose(key: str, shot_id: str):
        folder = path('runs', key)
        result = read(verified(folder, 'results.json'))
        if shot_id not in {r['shot_id'] for r in result['records']}:
            raise HTTPException(404, 'Shot not found in this run.')
        return read(verified(folder, shot_id + '.pose.json'))

    @api.get('/api/upload-profiles')
    def profiles():
        from courtvision.uploads.profiles import list_profiles
        return list_profiles(store)

    @api.post('/api/upload-runs/{key}/profile')
    async def profile(key: str, request: Request):
        from courtvision.uploads.profiles import enrol
        options = await body(request)
        if not isinstance(options, dict):
            raise HTTPException(400, 'Choose reviewed reference shots.')
        verified(path('runs', key), 'results.json')
        try:
            return await run_in_threadpool(enrol, store, key, options.get('shot_ids'), options.get('reviewed'))
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, str(exc))
