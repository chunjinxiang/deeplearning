"""Recorded review plus opt-in live sessions; models load only on Live Start."""
from pathlib import Path
from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .data import load_review, verified_media
from .pose_overlay import load_pose_overlay

STATIC = Path(__file__).parent / 'static'


def create_app(review=None, media=None, live_service=None, device='auto', upload_store=None, upload_jobs=None,
               pose_reader=load_pose_overlay):
    from app.live.routes import install_live_routes
    from app.live.service import DashboardLiveService
    try:
        data = load_review() if review is None else review
        video = verified_media(data) if review is None else media
    except FileNotFoundError:
        # A portable live bundle need not carry private recorded-analysis caches.
        data, video = None, None
    except ValueError as error:
        # A saved recorded input failed verification. Keep live camera and upload analysis available;
        # the page reports recorded review as unavailable instead of the whole dashboard failing to start.
        print(f'Recorded review unavailable: {error}', flush=True)
        data, video = None, None
    service = live_service or DashboardLiveService(device)
    @asynccontextmanager
    async def lifespan(api):
        yield
        if api.state.upload_jobs is not None:
            await run_in_threadpool(api.state.upload_jobs.shutdown)
        await run_in_threadpool(service.shutdown)
    api = FastAPI(title='CourtVision shooting dashboard', docs_url=None, redoc_url=None, lifespan=lifespan)
    @api.middleware('http')
    async def current_dashboard_assets(request, call_next):
        response = await call_next(request)
        if request.url.path == '/' or request.url.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-store'
        return response
    install_live_routes(api, service)
    from app.uploads.routes import install_upload_routes
    install_upload_routes(api, device, upload_store, upload_jobs)
    api.mount('/static', StaticFiles(directory=STATIC), name='static')

    @api.get('/')
    def index():
        return FileResponse(STATIC / 'index.html')

    @api.get('/api/review')
    def results():
        if data is None:
            raise HTTPException(503,'Recorded review assets are unavailable in this copy. Live shooting is available.')
        return {**data, 'media_available': video is not None}

    @api.get('/api/shots/{shot_id}')
    def shot(shot_id: str):
        if data is None:
            raise HTTPException(503,'Recorded review assets are unavailable.')
        for row in data['records']:
            if row['shot_id'] == shot_id:
                return row
        raise HTTPException(404, 'Shot not found.')

    @api.get('/media/review.mp4')
    def recording():
        if video is None:
            raise HTTPException(404, 'Prepare playback with python -m app.recorded.prepare_media')
        return FileResponse(Path(video), media_type='video/mp4')

    @api.get('/api/shots/{shot_id}/pose')
    def pose(shot_id: str):
        if data is None:
            raise HTTPException(503,'Recorded pose assets are unavailable.')
        try:
            return pose_reader(data,shot_id)
        except KeyError:
            raise HTTPException(404,'Shot not found.')
        except (ValueError,OSError):
            raise HTTPException(409,'Pose evidence could not be verified. Existing results are unchanged.')

    return api
