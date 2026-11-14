"""Session/calibration persistence and bounded-memory video processing service."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import json
import re
import threading
import uuid
import cv2
import numpy as np
from courtvision.shot_chart import read_frame
from courtvision.video_paths import get_project_root
from courtvision.court_registration_v2.core import digest,read_json,write_json
from courtvision.court_registration_v2.video_tracking import LOCAL,NAMES,project
from .contracts import BackendError,VERSION,COORDINATES,integer,named_calibration,encoded_image
from .detection import optional_local_detector,UnavailableDetector
from .processor import FrameProcessor,frame_digest
from .video_inputs import admit_video,MAX_VIDEO_BYTES


def identifier(prefix):return prefix+'_'+uuid.uuid4().hex
def now():return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    id:str
    video:object
    stamp:tuple
    folder:Path
    admission:dict
    pending:dict|None=None
    calibration:dict|None=None
    orientation:dict|None=None
    orientation_reference:dict|None=None
    run:dict|None=None
    busy:bool=False
    lock:object=field(default_factory=threading.RLock)


class CourtVisionService:
    """JSON-compatible public operations. Session state is per server process.

    Saved calibrations survive restart and can be loaded into a fresh session.
    Video processing is forward-only from the confirmed reference frame; no
    implicit mapping is produced for its uncalibrated prefix.
    """
    def __init__(self,storage_directory=None,*,detector=None,player_weights=None,max_video_bytes=MAX_VIDEO_BYTES,
                 shot_data_kind='model_predictions'):
        self.storage=Path(storage_directory or get_project_root()/'outputs/backend_sessions').resolve()
        self.storage.mkdir(parents=True,exist_ok=True)
        self.max_video_bytes=max_video_bytes
        if shot_data_kind not in {'model_predictions','synthetic_demo'}:
            raise ValueError('Shot data kind must be model_predictions or synthetic_demo.')
        self.shot_data_kind=shot_data_kind
        self.detector=detector if detector is not None else optional_local_detector(player_weights,self.storage/'detector_settings')
        self.sessions={};self.lock=threading.RLock();self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='courtvision')

    def close(self):self.executor.shutdown(wait=True)

    def _session(self,session_id):
        with self.lock:s=self.sessions.get(session_id)
        if s is None:raise BackendError('session_not_found','Unknown session; create a session after a server restart.',status=404)
        return s

    def _idle(self,s):
        if s.busy:raise BackendError('session_busy','Wait for the active processing job before changing calibration.',status=409)

    def _guard(self,s,strong=False):
        try:stat=s.video.path.stat()
        except OSError as exc:raise BackendError('source_changed','The selected video is no longer available.',status=409) from exc
        if (stat.st_size,stat.st_mtime_ns)!=s.stamp or (strong and digest(s.video.path)!=s.video.sha256):
            raise BackendError('source_changed','Video changed after selection; create a fresh session.',status=409)

    def _source(self,s):
        return dict(video_sha256=s.video.sha256,width=s.video.width,height=s.video.height,
            fps=s.video.fps,total_frames=s.video.frames,filename=s.video.path.name,
            duration_seconds=s.video.frames/s.video.fps,duration_is_estimate=True,
            frame_count_source='container_metadata')

    def create_session(self,video_source,*,rights_confirmed=False,declared_by=None):
        """Open a permitted source. Only an explicit True records a rights attestation.

        Without one, declared_by is an optional session label, not a declarant.
        """
        video,stamp,admission=admit_video(video_source,rights_confirmed=rights_confirmed,
            declared_by=declared_by,max_bytes=self.max_video_bytes)
        sid=identifier('s');folder=self.storage/'sessions'/sid;folder.mkdir(parents=True)
        s=Session(sid,video,stamp,folder,admission)
        with self.lock:self.sessions[sid]=s
        write_json(folder/'source.json',self._source(s))
        write_json(folder/'admission.json',dict(session_id=sid,**admission))
        return self.get_session(sid)

    def get_session(self,session_id):
        s=self._session(session_id)
        with s.lock:
            return dict(schema_version=VERSION,session_id=s.id,video=self._source(s),coordinate_system=deepcopy(COORDINATES),
                admission=deepcopy(s.admission),
                orientation_reference=deepcopy(s.orientation_reference),
                calibration_status='preview_pending' if s.pending else ('confirmed' if s.calibration else 'required'),
                calibration_id=s.calibration['calibration_id'] if s.calibration else None,
                processing=self._run_status(s.run),detector_configured=not isinstance(self.detector,UnavailableDetector))

    @staticmethod
    def _run_status(run):
        if run is None:return dict(status='not_started')
        return {k:deepcopy(v) for k,v in run.items() if k not in {'offsets','folder','external','future','calibration'}}

    def get_frame(self,session_id,frame_index,*,max_width=1280):
        s=self._session(session_id);integer(frame_index,'frame_index',0,s.video.frames-1);self._guard(s)
        try:im=read_frame(s.video,frame_index)
        except (ValueError,cv2.error) as exc:raise BackendError('frame_decode_failed',str(exc)) from exc
        return dict(schema_version=VERSION,session_id=s.id,frame_index=frame_index,timestamp_seconds=frame_index/s.video.fps,
            image=encoded_image(im,max_width),source_sha256=s.video.sha256)

    def reset_calibration(self,session_id):
        """Explicit reinitialization retains physical anchors, never old positions."""
        s=self._session(session_id)
        with s.lock:
            self._idle(s)
            s.pending=None;s.calibration=None;s.run=None
        return self.get_session(session_id)

    def preview_calibration(self,session_id,frame_index,four_points,orientation=None,*,max_width=1280):
        s=self._session(session_id)
        with s.lock:
            self._idle(s)
            # Even a rejected new draft revokes the old calibration/results.
            s.pending=None;s.calibration=None;s.run=None
            integer(frame_index,'frame_index',0,s.video.frames-1);self._guard(s,strong=True)
            cal=named_calibration(four_points,orientation if orientation is not None else s.orientation,s.video.width,s.video.height)
            orientation=cal['orientation']
            if s.orientation is not None and orientation!=s.orientation:
                raise BackendError('orientation_conflict','Keep the same physical corners in this session; open a new session for a different basket.',status=409)
            im=read_frame(s.video,frame_index)
            cal.update(preview_id=identifier('p'),confirmed=False,source=self._source(s),reference_frame=frame_index,
                reference_frame_sha256=frame_digest(im),created_at=now())
            H=np.array(cal['fit']['H_court_to_image']);polylines=[]
            for name,points in [('paint_boundary',LOCAL[[0,2,3,1,0]])]:
                pts=project(points,H);polylines.append(dict(name=name,original_pixels=pts.tolist()))
                cv2.polylines(im,[np.rint(pts).astype(np.int32)],False,(50,240,240),max(2,s.video.width//700),cv2.LINE_AA)
            for name,xy in zip(NAMES,project(LOCAL,H)):
                point=tuple(np.rint(xy).astype(int));cv2.circle(im,point,10,(50,255,50),3)
                cv2.putText(im,name,point,cv2.FONT_HERSHEY_SIMPLEX,max(.5,s.video.width/2500),(50,255,50),2)
            s.pending=cal;s.run=None
            return dict(schema_version=VERSION,session_id=s.id,status='preview_pending',preview_id=cal['preview_id'],
                reference_frame=frame_index,geometry=cal['fit'],orientation=orientation,coordinate_system=deepcopy(COORDINATES),
                overlay_polylines=polylines,overlay_image=encoded_image(im,max_width),
                confirmation_required=True,orientation_reference=deepcopy(s.orientation_reference),
                warnings=['Check the actual basket/free-throw edges and corner identities visually. Geometry checks cannot prove semantics.','Four-point fit residual is not independent accuracy.'])

    def confirm_calibration(self,session_id,*,preview_id,orientation_confirmed,reviewer=None,same_corners_confirmed=False):
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True)
            if s.pending is None or s.pending['preview_id']!=preview_id:
                raise BackendError('stale_preview','Preview is absent or was superseded; preview again.',status=409)
            if orientation_confirmed is not True:
                raise BackendError('confirmation_required','Explicit corner/orientation confirmation is required.',status=409)
            if reviewer is not None and (not isinstance(reviewer,str) or len(reviewer)>200):
                raise BackendError('invalid_request','Optional confirmation label must be text, at most 200 characters.')
            local=s.pending['orientation'].get('kind')=='session_local'
            if local and s.orientation_reference is not None and same_corners_confirmed is not True:
                raise BackendError('corner_identity_confirmation_required',
                    'Compare with the saved A/B/C/D guide and confirm these are the same physical corners. A different basket needs a new session.',status=409)
            cal=deepcopy(s.pending);cal.update(confirmed=True,calibration_id=identifier('c'),
                reviewer=(reviewer.strip() or None) if reviewer is not None else None,
                confirmation_actor=dict(kind='session_user',session_id=s.id),confirmed_at=now())
            if local:
                cal['same_corners_confirmed']=same_corners_confirmed is True
            if s.orientation_reference is None:
                s.orientation_reference=dict(frame_index=cal['reference_frame'],points=deepcopy(cal['points']),
                    source=deepcopy(cal['source']),reference_frame_sha256=cal['reference_frame_sha256'],
                    calibration_id=cal['calibration_id'])
                write_json(s.folder/'orientation_reference.json',s.orientation_reference)
            s.calibration=cal;s.orientation=deepcopy(cal['orientation']);s.pending=None;s.run=None
            return dict(schema_version=VERSION,session_id=s.id,status='confirmed',calibration_id=cal['calibration_id'],reference_frame=cal['reference_frame'],coordinate_system=deepcopy(COORDINATES))

    def save_calibration(self,session_id):
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True)
            if s.pending or not s.calibration:raise BackendError('calibration_not_confirmed','Confirm the latest preview before saving.',status=409)
            folder=self.storage/'calibrations';folder.mkdir(exist_ok=True);cal=deepcopy(s.calibration)
            path=folder/(cal['calibration_id']+'.json')
            if path.exists():
                if read_json(path)!=cal:raise BackendError('calibration_conflict','Saved calibration is immutable.',status=409)
            else:
                with path.open('x',encoding='utf-8') as f:json.dump(cal,f,indent=2,allow_nan=False)
            return dict(schema_version=VERSION,calibration_id=cal['calibration_id'],status='saved',source=cal['source'])

    def load_calibration(self,session_id,calibration_id):
        if not isinstance(calibration_id,str) or not re.fullmatch(r'c_[0-9a-f]{32}',calibration_id):raise BackendError('invalid_request','Invalid calibration identifier.')
        s=self._session(session_id)
        with s.lock:
            self._idle(s)
            s.pending=None;s.calibration=None;s.run=None
            self._guard(s,strong=True);path=self.storage/'calibrations'/(calibration_id+'.json')
            if not path.is_file():raise BackendError('calibration_not_found','Calibration does not exist in this service storage.',status=404)
            try:
                cal=read_json(path)
                if not isinstance(cal,dict) or not isinstance(cal.get('source'),dict):
                    raise ValueError('Expected a calibration object with source metadata.')
            except (ValueError,OSError,TypeError) as exc:
                raise BackendError('invalid_calibration','Cannot read saved calibration: '+str(exc)) from exc
            source=self._source(s)
            if any(cal.get('source',{}).get(k)!=source[k] for k in ['video_sha256','width','height','fps','total_frames']):
                raise BackendError('calibration_source_mismatch','Saved calibration belongs to a different video or frame grid.',status=409)
            if cal.get('confirmed') is not True or cal.get('coordinate_system')!=COORDINATES:
                raise BackendError('invalid_calibration','Saved calibration is not confirmed or uses another coordinate system.')
            try:
                checked=named_calibration(cal['points'],cal['orientation'],s.video.width,s.video.height)
                stored=np.asarray(cal['fit']['H_court_to_image'],dtype=float)
                if stored.shape!=(3,3) or not np.allclose(checked['fit']['H_court_to_image'],stored,atol=1e-8):
                    raise ValueError('Stored homography does not match its named points.')
                integer(cal['reference_frame'],'reference_frame',0,s.video.frames-1)
                im=read_frame(s.video,cal['reference_frame'])
                reference_hash=cal['reference_frame_sha256']
            except (ValueError,TypeError,KeyError,cv2.error) as exc:
                raise BackendError('invalid_calibration',str(exc)) from exc
            if frame_digest(im)!=reference_hash:raise BackendError('calibration_source_mismatch','Reference pixels differ.',status=409)
            preview=self.preview_calibration(s.id,cal['reference_frame'],cal['points'],cal['orientation'])
            s.pending['loaded_from_calibration_id']=calibration_id
            preview['loaded_from_calibration_id']=calibration_id
            return preview

    def process_video(self,session_id,*,end_frame=None,external_detections=None,detection_source='external',background=False):
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True)
            if s.pending or not s.calibration:raise BackendError('calibration_not_confirmed','Confirm calibration before processing.',status=409)
            start=s.calibration['reference_frame'];end=s.video.frames-1 if end_frame is None else integer(end_frame,'end_frame',start,s.video.frames-1)
            external=None
            if external_detections is not None:
                if not isinstance(external_detections,dict):raise BackendError('invalid_request','external_detections must map frame index to detection lists.')
                external={}
                for key,value in external_detections.items():
                    if isinstance(key,str) and key.isdecimal():key=int(key)
                    integer(key,'external detection frame',start,end)
                    if key in external or not isinstance(value,list):raise BackendError('invalid_request','Duplicate frame or invalid detection list.')
                    external[key]=deepcopy(value)
            if detection_source not in {'external','fixture'}:raise BackendError('invalid_request','detection_source must be external or fixture.')
            rid=identifier('r');folder=s.folder/'runs'/rid;folder.mkdir(parents=True)
            run=dict(run_id=rid,status='queued',requested_range=[start,end],unprocessed_prefix=[0,start-1] if start else None,
                processed_frames=0,last_processed_frame=None,registration_accepted_frames=0,registration_rejected_frames=0,
                calibration_id=s.calibration['calibration_id'],source_sha256=s.video.sha256,created_at=now(),error=None,
                offsets={},folder=folder,external=external,detection_source=detection_source,calibration=deepcopy(s.calibration))
            s.run=run;s.busy=True
            if background:
                run['future']=self.executor.submit(self._execute,s,run)
                return dict(schema_version=VERSION,session_id=s.id,**self._run_status(run))
        self._execute(s,run)
        return dict(schema_version=VERSION,session_id=s.id,**self._run_status(run))

    def _execute(self,s,run):
        cap=None
        try:
            with s.lock:run['status']='processing'
            self._guard(s,strong=True)
            detector=self.detector if run['external'] is None else UnavailableDetector('External detections missing for this frame.')
            engine=FrameProcessor(run['calibration'],detector)
            from .temporal import TemporalPositions
            temporal=TemporalPositions()
            start,end=run['requested_range'];cap=cv2.VideoCapture(str(s.video.path));cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            with (run['folder']/'frames.jsonl').open('wb') as stream:
                for index in range(start,end+1):
                    self._guard(s);ok,frame=cap.read()
                    if not ok:raise BackendError('frame_decode_failed',f'Cannot decode requested frame {index}.')
                    supplied=run['external'].get(index) if run['external'] is not None else None
                    result=engine.process_frame(index,index/s.video.fps,frame,detections=supplied,detection_source=run['detection_source'])
                    temporal.update(result,frame)
                    from .diagnostics import frame_counts
                    result['counts']=frame_counts(result)
                    result.update(session_id=s.id,run_id=run['run_id'],source_sha256=s.video.sha256)
                    line=(json.dumps(result,allow_nan=False)+'\n').encode('utf-8');offset=stream.tell();stream.write(line);stream.flush()
                    with s.lock:
                        run['offsets'][index]=offset;run['processed_frames']+=1;run['last_processed_frame']=index
                        run['registration_accepted_frames' if result['registration']['valid'] else 'registration_rejected_frames']+=1
                    if not result['registration']['valid']:
                        with s.lock:run['status']='reinitialization_required'
                        break
                else:
                    with s.lock:run['status']='completed'
        except Exception as exc:
            with s.lock:
                run['status']='failed';run['error']=(exc.response()['error'] if isinstance(exc,BackendError) else dict(code='processing_failed',message=str(exc)))
        finally:
            if cap is not None:cap.release()
            with s.lock:
                run['finished_at']=now()
                try:
                    write_json(run['folder']/'summary.json',self._run_status(run));write_json(run['folder']/'index.json',run['offsets'])
                finally:s.busy=False

    def get_frame_results(self,session_id,frame_index):
        s=self._session(session_id);integer(frame_index,'frame_index',0,s.video.frames-1)
        with s.lock:
            run=s.run
            if run is None or frame_index not in run['offsets']:
                raise BackendError('frame_not_processed','No result for this frame in the current calibration run.',status=409)
            path=run['folder']/'frames.jsonl';offset=run['offsets'][frame_index]
        with path.open('rb') as f:f.seek(offset);result=json.loads(f.readline())
        return result

    def analyze_shots(self,session_id,*,provider=None,hoop_reference=None):
        """Optional post-process: providers cannot rewrite player/run results."""
        from .shots import LocalShotBaseline, validate_events
        from .shot_events import normalize_events, merge_events
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True)
            run=s.run
            if run is None or not run.get('processed_frames') or 'finished_at' not in run:
                raise BackendError('frames_required','Finish a mapping segment before analyzing shots.',status=409)
            s.busy=True
        try:
            context=self._shot_context(s,hoop_reference)
            answer=(provider or LocalShotBaseline()).analyze(context)
            if not isinstance(answer,dict) or 'events' not in answer:
                raise BackendError('invalid_shot_events','Provider must return an events list and optional diagnostics.')
            # Retain the existing strict baseline contract before normalizing.
            legacy=[e for e in answer['events'] if isinstance(e,dict) and e.get('schema_version')=='1.0'] if isinstance(answer['events'],list) else []
            validate_events(legacy,context)
            events,_=merge_events([],normalize_events(answer['events'],context))
            self._guard(s,strong=True)
            return self._store_shots(s,events,answer.get('diagnostics',{}))
        finally:
            with s.lock:s.busy=False

    def get_shots(self,session_id):
        s=self._session(session_id)
        with s.lock:
            if s.run is None or not s.run.get('shot_analysis_id'):
                return dict(schema_version='1.1',events=[],status='not_run')
            return read_json(self.storage/'shots'/(s.run['shot_analysis_id']+'.json'))

    def _shot_context(self,s,hoop_reference=None):
        from .shots import ShotContext
        run=s.run
        if run is None or not run.get('processed_frames') or 'finished_at' not in run:
            raise BackendError('frames_required','Finish a mapping segment before using shot events.',status=409)
        return ShotContext(s.video,run['requested_range'][0],run['last_processed_frame'],
            lambda f:self.get_frame_results(s.id,f),self.detector,deepcopy(hoop_reference),
            s.id,run['run_id'],self.shot_data_kind)

    def _store_shots(self,s,events,diagnostics,import_result=None):
        from .shot_events import EVENT_VERSION, shot_summary
        context=self._shot_context(s)
        aid=identifier('shots');folder=self.storage/'shots';folder.mkdir(exist_ok=True)
        response=dict(schema_version=EVENT_VERSION,analysis_id=aid,session_id=s.id,run_id=s.run['run_id'],
            source_sha256=s.video.sha256,filename=s.video.path.name,fps=s.video.fps,
            frame_range=[context.start_frame,context.end_frame],coordinate_system=deepcopy(COORDINATES),
            data_kind=self.shot_data_kind,events=events,diagnostics=diagnostics,summary=shot_summary(events))
        if import_result is not None:response['import_result']=import_result
        try:serialized=json.dumps(response,indent=2,allow_nan=False)
        except (TypeError,ValueError) as exc:raise BackendError('invalid_shot_events','Provider diagnostics must be finite JSON.') from exc
        with (folder/(aid+'.json')).open('x',encoding='utf-8') as stream:stream.write(serialized)
        with s.lock:
            s.run['shot_analysis_id']=aid
            s.run.pop('shot_artifact_id',None)
        return response

    def import_shots(self,session_id,document):
        """Atomic merge by shot_id in this run; identical retries never add counts."""
        from .shot_events import JsonShotProvider, normalize_events, merge_events
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True)
            context=self._shot_context(s);s.busy=True
        try:
            incoming=normalize_events(JsonShotProvider(document).analyze(context)['events'],context)
            current=self.get_shots(session_id)
            events,counts=merge_events(current['events'],incoming)
            self._guard(s,strong=True)
            if not counts['added'] and current.get('analysis_id'):
                return dict(current,import_result=counts)
            return self._store_shots(s,events,{'provider':'json_import','ground_truth':False},counts)
        finally:
            with s.lock:s.busy=False

    def get_shot_summary(self,session_id):
        from .shot_events import shot_summary
        data=self.get_shots(session_id)
        return dict(shot_summary(data['events']),analysis_id=data.get('analysis_id'),
                    data_kind=data.get('data_kind',self.shot_data_kind))

    def render_shot_chart(self,session_id,*,analysis_id=None):
        from .shot_chart_rendering import render_shot_artifacts
        s=self._session(session_id)
        with s.lock:
            self._idle(s);self._guard(s,strong=True);self._shot_context(s)
            data=self.get_shots(session_id)
            if not data.get('analysis_id'):
                raise BackendError('shots_required','Run the optional baseline or import shot events first.',status=409)
            if analysis_id is not None and analysis_id!=data['analysis_id']:
                raise BackendError('shot_analysis_changed','Shot events changed; refresh before rendering.',status=409)
            s.busy=True
        try:
            aid=identifier('chart');folder=self.storage/'shot_charts'/aid
            manifest=render_shot_artifacts(data,folder,aid)
            self._guard(s,strong=True)
            with s.lock:s.run['shot_artifact_id']=aid
            return manifest
        finally:
            with s.lock:s.busy=False

    def get_shot_artifacts(self,session_id):
        s=self._session(session_id)
        with s.lock:
            aid=s.run.get('shot_artifact_id') if s.run else None
            if aid is None:return dict(status='not_rendered',files=[])
            return read_json(self.storage/'shot_charts'/aid/'manifest.json')

    def shot_artifact_file(self,session_id,artifact_id,filename):
        """Allowlisted files from this session/run only; no client filesystem paths."""
        from .shot_chart_rendering import ARTIFACT_TYPES
        s=self._session(session_id)
        if not re.fullmatch(r'chart_[0-9a-f]{32}',artifact_id) or filename not in ARTIFACT_TYPES:
            raise BackendError('artifact_not_found','Unknown shot artifact.',status=404)
        folder=self.storage/'shot_charts'/artifact_id
        try:manifest=read_json(folder/'manifest.json')
        except (OSError,ValueError) as exc:raise BackendError('artifact_not_found','Shot artifact is unavailable.',status=404) from exc
        with s.lock:
            if manifest['session_id']!=s.id or not s.run or manifest['run_id']!=s.run['run_id']:
                raise BackendError('artifact_not_found','Artifact does not belong to this session/run.',status=404)
        return folder/filename
