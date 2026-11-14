"""Local read-only interface. Never imports model modules."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .data import load_review, verified_media
from .pose_overlay import load_pose_overlay

STATIC = Path(__file__).parent / 'static'


def create_app(review=None, media=None):
    data = load_review() if review is None else review
    video = verified_media(data) if review is None else media
    api = FastAPI(title='CourtVision recorded review', docs_url=None, redoc_url=None)
    api.mount('/static', StaticFiles(directory=STATIC), name='static')

    @api.get('/')
    def index():
        return FileResponse(STATIC / 'index.html')

    @api.get('/api/review')
    def results():
        return {**data, 'media_available': video is not None}

    @api.get('/api/shots/{shot_id}')
    def shot(shot_id: str):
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
        try:
            return load_pose_overlay(data,shot_id)
        except KeyError:
            raise HTTPException(404,'Shot not found.')
        except (ValueError,OSError):
            raise HTTPException(409,'Pose evidence could not be verified. Existing results are unchanged.')

    return api
