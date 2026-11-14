"""Optional localhost HTTP adapter. Computer vision remains in CourtVisionService.

Run with uvicorn courtvision.backend.http_api:create_app --factory --host 127.0.0.1.
This single-process development server is not an authenticated production service.
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import os
import hashlib
import re
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, RootModel

from courtvision.video_paths import get_project_root, VIDEO_SUFFIXES
from .contracts import BackendError, FRAME_RESULT_SCHEMA, VERSION
from .service import CourtVisionService
from .video_inputs import require_inference_source
from .shot_events import (SHOT_IMPORT_SCHEMA, SHOT_COLLECTION_SCHEMA, SUMMARY_SCHEMA, ARTIFACT_SCHEMA)


class InputModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class SessionRequest(InputModel):
    video_source: str
    rights_confirmed: StrictBool = Field(default=False, description='Optional actual user attestation. Never infer True from file selection.')
    declared_by: str | None = Field(default=None, min_length=1, max_length=200,
        description='Optional session label; declarant label only when rights_confirmed is explicitly true.')


class Point(InputModel):
    x: float = Field(strict=True)
    y: float = Field(strict=True)
    visibility: Literal['visible']


class Orientation(InputModel):
    visible_end: Literal['end_0', 'end_1']
    end_anchor: str
    side_0_anchor: str
    side_1_anchor: str


class SessionLocalOrientation(InputModel):
    kind: Literal['session_local'] = 'session_local'
    convention: Literal['paint_perimeter_v1'] = 'paint_perimeter_v1'


class PreviewRequest(InputModel):
    frame_index: StrictInt = Field(ge=0)
    four_points: dict[str, Point]
    orientation: Orientation | SessionLocalOrientation | None = None
    max_width: StrictInt = Field(default=1280, ge=32, le=8192)


class ConfirmationRequest(InputModel):
    preview_id: str
    reviewer: str | None = Field(default=None, max_length=200)
    orientation_confirmed: StrictBool
    same_corners_confirmed: StrictBool = False


class ProcessRequest(InputModel):
    end_frame: StrictInt | None = Field(default=None, ge=0)
    external_detections: dict[str, list[dict]] | None = None
    detection_source: Literal['external', 'fixture'] = 'external'


class ShotRequest(InputModel):
    hoop_reference: dict | None = None


# Core JSON Schemas are the single contract source. The service performs
# semantic validation against the actual session/run and saved player results.
class ShotImportRequest(RootModel[dict]):
    model_config = ConfigDict(json_schema_extra=SHOT_IMPORT_SCHEMA)


class ShotCollectionResponse(RootModel[dict]):
    model_config = ConfigDict(json_schema_extra=SHOT_COLLECTION_SCHEMA)


class ShotSummaryResponse(RootModel[dict]):
    model_config = ConfigDict(json_schema_extra=SUMMARY_SCHEMA)


class ShotArtifactsResponse(RootModel[dict]):
    model_config = ConfigDict(json_schema_extra=ARTIFACT_SCHEMA)


class ShotRenderRequest(InputModel):
    analysis_id: str | None = None


def create_app(service=None, *, allowed_video_roots=None, upload_limit_bytes=8 * 1024**3, shot_provider=None):
    """Factory; tests/embedding can inject a service and permitted filesystem roots."""
    own_service = service is None
    service = service or CourtVisionService(
        os.environ.get('COURTVISION_BACKEND_STORAGE'),
        player_weights=os.environ.get('COURTVISION_PLAYER_WEIGHTS'))
    uploads = service.storage / 'uploads'
    uploads.mkdir(exist_ok=True)
    roots = [Path(p).resolve() for p in
             (allowed_video_roots or [get_project_root() / 'data/videos'])]
    roots.append(uploads.resolve())

    @asynccontextmanager
    async def lifespan(app):
        yield
        if own_service:
            service.close()

    app = FastAPI(title='CourtVision Registration Backend', version=VERSION, lifespan=lifespan)
    app.state.service = service
    app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:3000',
        'http://localhost:5173', 'http://127.0.0.1:3000', 'http://127.0.0.1:5173'],
        allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])

    @app.exception_handler(BackendError)
    async def backend_error(request, exc):
        return JSONResponse(status_code=exc.status, content=exc.response())

    @app.exception_handler(RequestValidationError)
    async def input_error(request, exc):
        # Do not echo entire uploaded payloads or non-JSON exception contexts.
        details = [{'location': list(e['loc']), 'message': e['msg']} for e in exc.errors()]
        return JSONResponse(status_code=422, content=BackendError(
            'invalid_request', 'Request does not match the API schema.', details={'fields': details}).response())

    def resolve_http_source(value):
        if not isinstance(value, str) or not value.strip():
            raise BackendError('invalid_video', 'Select a filename or upload token.')
        if value.startswith('uploads/'):
            candidate = service.storage / value
        elif Path(value).is_absolute():
            candidate = Path(value)
        elif len(Path(value).parts) == 1:
            candidate = roots[0] / value
        else:
            candidate = get_project_root() / value
        candidate = candidate.resolve()
        if not any(candidate.is_relative_to(root) for root in roots):
            raise BackendError('source_not_allowed', 'HTTP video inputs must be inside a configured video root or uploads.', status=403)
        return candidate

    @app.get('/health')
    def health():
        return {'schema_version': VERSION, 'status': 'ok', 'mode': 'local_single_worker'}

    @app.get('/schemas/frame-result')
    def frame_schema():
        return FRAME_RESULT_SCHEMA

    @app.get('/schemas/shot-event')
    def shot_schema(version: Literal['1.0','1.1']='1.1'):
        if version=='1.0':
            from .shots import SHOT_EVENT_SCHEMA
        else:
            from .shot_events import SHOT_EVENT_SCHEMA
        return SHOT_EVENT_SCHEMA

    @app.get('/schemas/shot-import')
    def shot_import_schema():
        return SHOT_IMPORT_SCHEMA

    @app.post('/sessions/{session_id}/shots',response_model=ShotCollectionResponse)
    def analyze_shots(session_id: str, body: ShotRequest):
        return service.analyze_shots(session_id,provider=shot_provider,hoop_reference=body.hoop_reference)

    @app.get('/sessions/{session_id}/shots',response_model=ShotCollectionResponse)
    def get_shots(session_id: str):
        return service.get_shots(session_id)

    @app.post('/sessions/{session_id}/shots/import',response_model=ShotCollectionResponse)
    def import_shots(session_id: str, body: ShotImportRequest):
        return service.import_shots(session_id,body.root)

    @app.get('/sessions/{session_id}/shots/summary',response_model=ShotSummaryResponse)
    def shot_summary(session_id: str):
        return service.get_shot_summary(session_id)

    @app.post('/sessions/{session_id}/shots/render',response_model=ShotArtifactsResponse)
    def render_shots(session_id: str, body: ShotRenderRequest | None=None):
        return service.render_shot_chart(session_id,analysis_id=body.analysis_id if body else None)

    @app.get('/sessions/{session_id}/shots/artifacts',response_model=ShotArtifactsResponse)
    def shot_artifacts(session_id: str):
        return service.get_shot_artifacts(session_id)

    @app.get('/sessions/{session_id}/shots/artifacts/{artifact_id}/{filename}',
        responses={200:{'description':'Generated PNG/SVG/JSON/CSV artifact',
                        'content':{'image/png':{},'image/svg+xml':{},'application/json':{},'text/csv':{}}}})
    def shot_artifact(session_id: str, artifact_id: str, filename: str):
        from .shot_chart_rendering import ARTIFACT_TYPES
        path=service.shot_artifact_file(session_id,artifact_id,filename)
        return FileResponse(path,media_type=ARTIFACT_TYPES[filename],filename=filename,
                            content_disposition_type='inline' if filename=='shot_chart.png' else 'attachment')

    @app.post('/videos', status_code=201)
    async def upload_video(request: Request, filename: str):
        # Raw binary body avoids buffering entire videos and multipart dependencies.
        if Path(filename).name != filename or not re.fullmatch(r'[A-Za-z0-9 _().-]+', filename):
            raise BackendError('invalid_video', 'Provide a simple video filename without directories.')
        if Path(filename).suffix.casefold() not in VIDEO_SUFFIXES:
            raise BackendError('invalid_video', 'Unsupported video extension.')
        require_inference_source(filename)
        final = uploads / (uuid.uuid4().hex + '_' + filename)
        partial = final.with_name(final.name + '.part')
        count = 0
        sha256 = hashlib.sha256()
        try:
            with partial.open('xb') as stream:
                async for chunk in request.stream():
                    count += len(chunk)
                    if count > min(upload_limit_bytes, service.max_video_bytes):
                        raise BackendError('upload_too_large', 'Upload exceeds the configured byte limit.', status=413)
                    sha256.update(chunk)
                    stream.write(chunk)
            if not count:
                raise BackendError('invalid_video', 'The uploaded body is empty.')
            require_inference_source(filename, sha256.hexdigest())
            # Unique names and exclusive creation preserve every existing file.
            partial.rename(final)
        finally:
            partial.unlink(missing_ok=True)
        return {'schema_version': VERSION, 'video_source': 'uploads/' + final.name,
                'bytes': count, 'status': 'uploaded_not_yet_validated'}

    @app.post('/sessions', status_code=201)
    def create_session(body: SessionRequest):
        return service.create_session(resolve_http_source(body.video_source),
            rights_confirmed=body.rights_confirmed, declared_by=body.declared_by)

    @app.get('/sessions/{session_id}')
    def session_status(session_id: str):
        return service.get_session(session_id)

    @app.get('/sessions/{session_id}/frames/{frame_index}')
    def get_frame(session_id: str, frame_index: int, max_width: int = 1280):
        return service.get_frame(session_id, frame_index, max_width=max_width)

    @app.post('/sessions/{session_id}/calibration/preview')
    def preview(session_id: str, body: PreviewRequest):
        return service.preview_calibration(session_id, **body.model_dump())

    @app.post('/sessions/{session_id}/calibration/reset')
    def reset(session_id: str):
        return service.reset_calibration(session_id)

    @app.post('/sessions/{session_id}/calibration/confirm')
    def confirm(session_id: str, body: ConfirmationRequest):
        return service.confirm_calibration(session_id, **body.model_dump())

    @app.post('/sessions/{session_id}/process', status_code=202)
    def process(session_id: str, body: ProcessRequest):
        return service.process_video(session_id, **body.model_dump(), background=True)

    @app.get('/sessions/{session_id}/results/{frame_index}')
    def results(session_id: str, frame_index: int):
        return service.get_frame_results(session_id, frame_index)

    @app.post('/sessions/{session_id}/calibrations')
    def save(session_id: str):
        return service.save_calibration(session_id)

    @app.post('/sessions/{session_id}/calibrations/{calibration_id}/load')
    def load(session_id: str, calibration_id: str):
        return service.load_calibration(session_id, calibration_id)

    return app
