"""Public Docker entry point for the dashboard, using one worker per Space."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

from fastapi import APIRouter, FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.live.form import ReferenceStore
from app.live.service import DashboardLiveService
from app.practice import server as practice
from app.recorded.server import create_app
from courtvision.uploads.profiles import list_profiles
from courtvision.uploads.storage import ROOT, Store, sha

DEMO_ASSETS = ROOT / 'deploy/huggingface'

@dataclass
class Workspace:
    dashboard: FastAPI
    folder: Path
    last_used: float
    requests: int = 0

    def close(self):
        jobs = self.dashboard.state.upload_jobs
        if jobs is not None:
            jobs.shutdown()
        self.dashboard.state.live_service.shutdown()
        shutil.rmtree(self.folder)


class VisitorWorkspaces:
    """Keep each browser's uploads, profiles, and live inference session private."""

    def __init__(self, app, spaces, root, review):
        self.app = app
        self.spaces = spaces
        self.root = root
        self.review = review
        self.public_lists = {
            '/api/uploads': [], '/api/upload-runs': [],
            '/api/upload-profiles': list_profiles(Store(DEMO_ASSETS)),
            '/api/live/profiles': {'profiles': ReferenceStore().list()},
        }

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope['path'].rstrip('/')
        if request.method == 'GET' and scope['path'] == '/' and 'visitor' not in request.session:
            request.session['visitor'] = secrets.token_hex(24)
        private = path.startswith('/api/upload') or path.startswith('/api/live/')
        public = path in {'/api/live/sample.mp4', '/api/live/court-sample', '/api/live/scorers'}
        if not private or public:
            return await self.app(scope, receive, send)

        async def respond(data, status=200):
            response = JSONResponse(data, status_code=status, headers={'Cache-Control': 'private, no-store'})
            await response(scope, receive, send)

        key = request.session.get('visitor')
        space = self.spaces.get(key)
        if request.method in ('GET', 'HEAD') and space is None:
            if path in self.public_lists:
                return await respond(self.public_lists[path])
            return await respond({'detail': 'Upload or run not found.'}, 404)
        if not key:
            return await respond({'error': 'Open the dashboard in this browser first.'}, 409)
        if request.method == 'POST':
            # Spaces terminates TLS before forwarding the request to the container.
            host = os.environ.get('SPACE_HOST')
            origin = 'https://' + host if host else str(request.base_url).rstrip('/')
            if request.headers.get('origin', origin) != origin:
                return await respond({'error': 'Use the dashboard address.'}, 403)
            if host:
                scope = dict(scope, scheme='https', headers=[
                    (k, host.encode() if k == b'host' else v) for k, v in scope['headers']])
        if space is None:
            if len(self.spaces) >= 4:
                return await respond({'error': 'All four demo workspaces are in use. Please try later.',
                                      'detail': 'All four demo workspaces are in use. Please try later.'}, 503)
            folder = Path(mkdtemp(dir=self.root))
            profiles = folder / 'live_profiles'
            profiles.mkdir(parents=True)
            for source in (ROOT / 'outputs/live_form_profiles_v1').glob('sample_navy_v1.*'):
                shutil.copyfile(source, profiles / source.name)
            service = DashboardLiveService('cpu', reference_store=ReferenceStore(profiles))
            uploads = Store(folder / 'uploads')
            shutil.copytree(DEMO_ASSETS / 'profiles', uploads.root / 'profiles')
            dashboard = create_app(review=self.review, live_service=service,
                                   device='cpu', upload_store=uploads)
            space = self.spaces[key] = Workspace(dashboard, folder, monotonic())

        async def private_send(message):
            if message['type'] == 'http.response.start':
                message['headers'] = list(message['headers']) + [(b'cache-control', b'private, no-store')]
            await send(message)

        space.requests += 1
        try:
            await space.dashboard(scope, receive, private_send)
        finally:
            space.last_used = monotonic()
            space.requests -= 1


def create_space():
    archive = DEMO_ASSETS / 'practice-review.json.gz'
    with gzip.open(archive, 'rt', encoding='utf-8') as stream:
        saved = json.load(stream)
    review = saved['review']
    if sha(practice.SAMPLE) != review['source_sha256']:
        raise ValueError('The demo recording differs from its prepared review.')
    review.update(media_url='/media/review.mp4', snapshot_name='Prepared practice review',
                  snapshot_sha256=sha(archive), practice_url='/practice')
    dashboard = create_app(review=review, media=practice.SAMPLE, device='cpu',
                           pose_reader=lambda data, shot_id: saved['poses'][shot_id])
    dashboard.add_api_route('/practice', practice.index)
    dashboard.include_router(practice.router)
    spaces = {}
    temp = TemporaryDirectory(prefix='courtvision-visitors-')

    async def expire_idle():
        while True:
            await asyncio.sleep(60)
            for key, space in list(spaces.items()):
                jobs = space.dashboard.state.upload_jobs
                if space.requests or monotonic() - space.last_used < 3600 or (jobs and jobs.pending):
                    continue
                del spaces[key]
                await run_in_threadpool(space.close)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(expire_idle())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for space in spaces.values():
                await run_in_threadpool(space.close)
            temp.cleanup()

    dashboard.include_router(APIRouter(lifespan=lifespan))
    dashboard.add_middleware(VisitorWorkspaces, spaces=spaces, root=Path(temp.name), review=review)
    dashboard.add_middleware(SessionMiddleware, secret_key=secrets.token_hex(32),
                             session_cookie='courtvision_visitor', https_only=bool(os.environ.get('SPACE_HOST')))
    return dashboard
