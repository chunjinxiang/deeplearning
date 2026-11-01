"""Precomputed video/court playback and separately attributed video reviews."""
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
import base64
import csv
import hashlib
import json
import math
import subprocess

import cv2
import numpy as np

from . import shot_chart as chart, camera_alignment as camera
from .core import Detection


def complete_player_observations(root, video, analysis, frame_count, *, device="cpu",
                                 infer_missing=False, progress=print):
    """Extend real player detections only; preserve the team's scored analysis."""
    from . import basic_detector as basic, core
    if type(frame_count) is not int or not 1 <= frame_count <= video.frames:
        raise ValueError("Player observation scope must be within the selected video.")
    if analysis.metadata["hashes"]["video"] != video.sha256:
        raise ValueError("Player observations belong to a different video.")
    if len(analysis.observations) >= frame_count:
        return analysis.observations[:frame_count]
    mode = "basic_demo" if "basic_demo" in analysis.metadata else "custom"
    inference = analysis.metadata["config"]["inference"]
    identity = dict(schema_version=1, video=video.record(), frame_count=frame_count,
                    model_sha256=analysis.metadata["hashes"]["model"], inference=inference,
                    device=str(device), detector_mode=mode,
                    scored_prefix=digest(analysis.observations),
                    detector_sources={"core":chart.pipeline.sha256(core.__file__),
                                      "basic":chart.pipeline.sha256(basic.__file__)})
    folder = Path(root)/"outputs/integration/player_observations"/video.sha256[:16]/digest(identity)
    observations_path, metadata_path = folder/"observations.json", folder/"metadata.json"
    if observations_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("identity") == identity
                and metadata.get("observations_sha256") == chart.pipeline.sha256(observations_path)):
            rows = json.loads(observations_path.read_text(encoding="utf-8"))
            if len(rows) == frame_count and all(r["frame"] == f for f,r in enumerate(rows)):
                progress(f"Restored real player observations for all {frame_count} playback frames.")
                return rows
    if not infer_missing:
        raise ValueError(f"Player observations cover {len(analysis.observations)}/{frame_count} playback frames. "
                         "Click Run Analysis to complete player detection for this playback scope.")
    model = Path(analysis.metadata["model"])
    if not model.is_file() or chart.pipeline.sha256(model) != identity["model_sha256"]:
        raise ValueError("The original analysis checkpoint is required to extend real player observations.")
    if chart.pipeline.sha256(video.path) != video.sha256:
        raise ValueError("Video changed since selection; select it again.")
    detector_type = basic.BasicDetector if mode == "basic_demo" else core.YOLODetector
    detector = detector_type(model, inference["confidence"], inference["image_size"], device)
    rows = list(analysis.observations)
    cap = cv2.VideoCapture(str(video.path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, len(rows))
    try:
        for f in range(len(rows), frame_count):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (video.height, video.width):
                raise ValueError(f"Cannot decode original source frame {f} for player detection.")
            detections = detector.predict(image)
            players = [dict(xyxy=list(d.xyxy), confidence=d.confidence)
                       for d in detections if d.label == "player"]
            rows.append(dict(frame=f, time_seconds=f/video.fps, players=players,
                             ball_x=None, ball_y=None, confidence=None, interpolated=False,
                             hoop=None, observation_source="real_player_detection_only"))
            if (f+1)%100 == 0 or f == frame_count-1:
                progress(f"Player detection: {f+1}/{frame_count} frames (scoring outputs unchanged)")
    finally:
        cap.release()
    folder.mkdir(parents=True, exist_ok=True)
    chart.json_write(observations_path, rows)
    chart.json_write(metadata_path, dict(identity=identity, observations_sha256=chart.pipeline.sha256(observations_path),
        original_scoring_frames=analysis.metadata["frames"], reused_prefix_frames=len(analysis.observations),
        player_detection_frames=frame_count, ball_tracking_or_scoring_rerun=False))
    return rows


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def prediction_key(shot):
    return digest({k:shot.get(k) for k in ("shot_id","start_frame","end_frame","release_frame","outcome")})


def empty_reviews(video):
    return dict(schema_version=1,video_sha256=video.sha256,image_size=[video.width,video.height],
                fps=video.fps,video_frames=video.frames,events=[])


def validate_reviews(document, video):
    expected = empty_reviews(video)
    if any(document.get(k)!=v for k,v in expected.items() if k!="events"):
        raise ValueError("Reviewed shots belong to a different video, resolution, FPS or review format.")
    ids,links = set(),set()
    if not isinstance(document.get("events"),list):
        raise ValueError("Reviewed events must be a list.")
    for row in document["events"]:
        if not isinstance(row,dict):
            raise ValueError("Each review must be an event object.")
        if not isinstance(row.get("review_id"),str) or not row["review_id"] or row["review_id"] in ids:
            raise ValueError("Every reviewed shot needs a unique review ID.")
        ids.add(row["review_id"])
        if row.get("prediction_id") is not None:
            link=(row["prediction_id"],row.get("prediction_fingerprint"))
            if not all(isinstance(v,str) and v for v in link) or link in links:
                raise ValueError("A prediction needs a valid fingerprint and at most one reviewed replacement.")
            links.add(link)
        release,decision = row.get("release_frame"),row.get("decision_frame")
        if (not all(type(f) is int for f in (release,decision))
                or not 0<=release<=decision<video.frames):
            raise ValueError("Review release/result frames must be ordered integers within this video.")
        if row.get("confirmed") is not True or row.get("outcome") not in {"made","missed","unknown"}:
            raise ValueError("Explicit visual confirmation and made/missed/unknown outcome are required.")
        x,y,f = row.get("foot_x"),row.get("foot_y"),row.get("location_frame")
        if x is None and y is None and f is None:
            continue
        if (type(f) is not int or not 0<=f<video.frames or abs(f-release)>math.ceil(video.fps)
                or x is None or y is None or not np.isfinite([x,y]).all()
                or not 0<=x<video.width or not 0<=y<video.height):
            raise ValueError("Shooter ground contact needs original pixels within one second of release.")
    return document


def save_reviews(root, video, document):
    validate_reviews(document,video)
    folder = chart.unique_directory(Path(root)/"outputs/integration/reviews"/video.sha256[:16],"review")
    chart.json_write(folder/"reviews.json",document)
    return folder/"reviews.json"


def load_reviews(root, video):
    paths = sorted((Path(root)/"outputs/integration/reviews"/video.sha256[:16]).glob("*/reviews.json"),
                   key=lambda p:p.stat().st_mtime,reverse=True)
    for p in paths:
        try:
            return validate_reviews(json.loads(p.read_text(encoding="utf-8")),video)
        except (ValueError,KeyError,TypeError,OSError):
            continue
    return empty_reviews(video)


def map_contact(x, y, alignment):
    if not alignment.get("valid"):
        return None
    try:
        H = np.asarray(alignment["H"])
        point = chart.image_to_court(x,y,H)
        nearby = [chart.image_to_court(x+dx,y+dy,H) for dx,dy in ((3,0),(-3,0),(0,3),(0,-3))]
        c = chart.get_court_settings()
        if (np.isfinite(point).all() and 0<=point[0]<=c["width"] and 0<=point[1]<=c["length"]
                and max(np.linalg.norm(np.asarray(p)-point) for p in nearby)<=1):
            return [float(point[0]),float(point[1])]
    except (ValueError,np.linalg.LinAlgError):
        pass
    return None


def map_events(video, analysis, document, alignments):
    validate_reviews(document,video)
    originals = analysis.shots if analysis else []
    associated = chart.associate_shots(analysis) if analysis else []
    auto = chart.map_shots(associated,video,alignments)
    rows = []
    for shot,row in zip(originals,auto):
        row.update(display_outcome=row["predicted_outcome"],source="automatic",
                   model_outcome=row["predicted_outcome"],reviewed_outcome=None,
                   release_frame=shot.get("release_frame") if shot.get("release_frame") is not None else shot["start_frame"],
                   decision_frame=shot["end_frame"],prediction_fingerprint=prediction_key(shot),
                   shooter_label=row.get("shooter_id") or "unlocated shooter",superseded=False)
        rows.append(row)
    for review in document["events"]:
        linked = next((r for r in rows if r["source"]=="automatic" and r["shot_id"]==review.get("prediction_id")
                       and r["prediction_fingerprint"]==review.get("prediction_fingerprint")),None)
        if linked:
            linked["superseded"] = True
        associated_review = dict(shot_id=review["review_id"],start_frame=review["release_frame"],
            end_frame=review["decision_frame"],outcome=review["outcome"],outcome_source="reviewed",
            location_frame=review.get("location_frame"),foot_x=review.get("foot_x"),foot_y=review.get("foot_y"),
            shooter_status="reviewed_ground_contact",shooter_id=review.get("shooter_label","reviewed shooter"),
            estimated_release_frame=review["release_frame"],release_quality="reviewed_release",
            exclusion_reason="missing_reviewed_shooter_location" if review.get("location_frame") is None else "")
        row = chart.map_shots([associated_review],video,alignments)[0]
        row.update(source="reviewed",display_outcome=review["outcome"],reviewed_outcome=review["outcome"],
                   model_outcome=linked["model_outcome"] if linked else None,
                   predicted_outcome=linked["model_outcome"] if linked else None,
                   release_frame=review["release_frame"],decision_frame=review["decision_frame"],
                   shooter_label=review.get("shooter_label","reviewed shooter"),superseded=False,
                   prediction_id=review.get("prediction_id"),reviewer=review.get("reviewer","video_review"),
                   note=review.get("note",""))
        rows.append(row)
    return rows


def active_events(rows, frame):
    return [r for r in rows if not r.get("superseded") and r["release_frame"]<=frame]


class CourtCanvas:
    """Existing court drawing, rendered once; positions remain in court metres."""
    def __init__(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        figure = Figure(figsize=(5.4,5.4),dpi=100)
        FigureCanvasAgg(figure)
        ax = figure.add_axes([.10,.09,.87,.86])
        court = chart.get_court_settings()
        for draw in (chart.draw_court_base,chart.draw_paint_area,chart.draw_three_point_line,
                     chart.draw_basket_details,chart.style_court):
            draw(ax,court)
        figure.canvas.draw()
        rgb = np.asarray(figure.canvas.buffer_rgba())[:,:,:3].copy()
        self.image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        origin = ax.transData.transform((0,0));unit = ax.transData.transform((1,1))-origin
        self.transform = dict(origin=[float(origin[0]),float(540-origin[1])],scale=[float(unit[0]),float(-unit[1])])

    def point(self, x, y):
        return tuple(round(a+b*c) for a,b,c in zip(self.transform["origin"],self.transform["scale"],(x,y)))

    def render(self, frame, timeline, rows):
        image = self.image.copy()
        for player in timeline.get("players",[]):
            p = self.point(*player["court"])
            cv2.circle(image,p,6,(210,105,25),-1)
            cv2.putText(image,str(player["index"]+1),(p[0]+7,p[1]+3),0,.35,(160,70,15),1,cv2.LINE_AA)
        for row in active_events(rows,frame):
            if row["mapping_status"]!="mapped":
                continue
            p = self.point(row["court_x"],row["court_y"])
            outcome = row["display_outcome"] if frame>=row["decision_frame"] else "unknown"
            if outcome=="made":
                cv2.circle(image,p,10,(35,127,8),3,cv2.LINE_AA)
            elif outcome=="missed":
                cv2.line(image,(p[0]-9,p[1]-9),(p[0]+9,p[1]+9),(29,24,203),3,cv2.LINE_AA)
                cv2.line(image,(p[0]-9,p[1]+9),(p[0]+9,p[1]-9),(29,24,203),3,cv2.LINE_AA)
            else:
                points=np.int32([[p[0],p[1]-9],[p[0]+9,p[1]],[p[0],p[1]+9],[p[0]-9,p[1]]])
                cv2.polylines(image,[points],True,(70,70,70),2,cv2.LINE_AA)
            cv2.putText(image,"R" if row["source"]=="reviewed" else "A",(p[0]+11,p[1]-8),0,.4,(20,20,20),1,cv2.LINE_AA)
        return image


def ffmpeg_executable():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("MP4 rendering requires: python -m pip install imageio-ffmpeg") from exc


class VideoWriter:
    def __init__(self,path,width,height,fps):
        self.log_path=Path(path).with_suffix(".ffmpeg.log")
        self.log=self.log_path.open("w",encoding="utf-8")
        self.process=subprocess.Popen([ffmpeg_executable(),"-y","-loglevel","error","-f","rawvideo",
            "-pix_fmt","bgr24","-s",f"{width}x{height}","-r",str(fps),"-i","pipe:0","-an",
            "-c:v","libx264","-preset","fast","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],
            stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.log,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))

    def write(self,image):
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self):
        try:
            self.process.stdin.close()
            code=self.process.wait(timeout=60)
        finally:
            self.log.close()
        if code:
            raise RuntimeError(f"MP4 encoding failed; see {self.log_path}")


def video_panel(image):
    height,width=image.shape[:2]
    scale=min(960/width,540/height)
    resized=cv2.resize(image,(round(width*scale),round(height*scale)))
    panel=np.full((540,960,3),24,np.uint8)
    x,y=(960-resized.shape[1])//2,(540-resized.shape[0])//2
    panel[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return panel


def ensure_proxy(root,video,count,progress=print):
    folder=Path(root)/"outputs/integration/video_proxies"/video.sha256[:16]
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"frames_0_{count-1}.mp4"
    sidecar=path.with_suffix(".json")
    if path.exists() and sidecar.exists():
        m=json.loads(sidecar.read_text())
        if m.get("sha256")==chart.pipeline.sha256(path) and m.get("source_sha256")==video.sha256:
            return path
    temporary=chart.unique_directory(folder,"encode")/"video.mp4"
    writer=VideoWriter(temporary,960,540,video.fps)
    cap=cv2.VideoCapture(str(video.path))
    try:
        for f in range(count):
            ok,im=cap.read()
            if not ok:raise ValueError(f"Cannot decode source frame {f}.")
            writer.write(video_panel(im))
            if (f+1)%150==0:progress(f"Playback proxy: {f+1}/{count} source frames")
    finally:
        cap.release();writer.close()
    temporary.replace(path)
    chart.json_write(sidecar,dict(source_sha256=video.sha256,frames=count,fps=video.fps,
                                  sha256=chart.pipeline.sha256(path),audio=False))
    return path


@dataclass
class DemoBundle:
    directory: Path
    data: dict
    rows: list
    proxy: Path


def prepare_bundle(root,video,analysis,calibrations,document,*,frame_count=None,mode="dynamic",
                   fixed_confirmed=False,player_observations=None,progress=print):
    count=frame_count if frame_count is not None else (analysis.metadata["frames"] if analysis else min(300,video.frames))
    if type(count) is not int or not 1<=count<=video.frames:
        raise ValueError("Playback frame count is outside this video.")
    if chart.pipeline.sha256(video.path)!=video.sha256:
        raise ValueError("Video changed since selection; select it again before playback/export.")
    validate_reviews(document,video)
    observations=player_observations if player_observations is not None else (analysis.observations if analysis else [])
    if player_observations is not None and (len(observations)<count or any(r["frame"]!=f for f,r in enumerate(observations))):
        raise ValueError("Player observations must cover every playback frame in original frame order.")
    by_frame={r["frame"]:r for r in observations}
    calibrations=sorted(calibrations,key=lambda c:(c.reference_frame,c.identifier))
    for cal in calibrations:camera.validate_for_video(cal,video)
    identity=dict(video_sha256=video.sha256,count=count,observations=digest(observations),
                  calibrations=[dict(H=c.H.tolist(),metadata=c.metadata) for c in calibrations],
                  mode=mode,fixed_confirmed=fixed_confirmed,camera_source=chart.pipeline.sha256(camera.__file__))
    cache=Path(root)/"outputs/integration/viewer_alignment"/video.sha256[:16]/(digest(identity)+".json")
    if cache.exists():
        alignments={int(k):v for k,v in json.loads(cache.read_text())["alignments"].items()}
    else:
        alignments=camera.align_video(video,calibrations,range(count),observations,
                                      mode=mode,fixed_confirmed=fixed_confirmed,progress=progress)
        cache.parent.mkdir(parents=True,exist_ok=True)
        chart.json_write(cache,dict(identity=identity,alignments={str(k):v for k,v in alignments.items()}))
    timeline=[]
    for f in range(count):
        alignment=alignments[f]
        observation=by_frame.get(f)
        mapped=[]
        if observation:
            for index,p in enumerate(observation["players"]):
                if p["confidence"]<.25:continue
                foot=Detection("player",p["confidence"],tuple(p["xyxy"])).floor_contact
                court=map_contact(*foot,alignment)
                if court is not None:
                    mapped.append(dict(index=index,foot=list(foot),court=court,box=p["xyxy"],confidence=p["confidence"]))
        status=("Court calibration/alignment unavailable: "+alignment.get("reason","") if not alignment.get("valid")
                else "No player observations for this frame" if observation is None
                else "No player ground contacts map into this half court" if not mapped
                else f"{len(mapped)} mapped player observations; frame-local labels")
        boxes=[dict(index=i,box=p["xyxy"],confidence=p["confidence"],
                    foot=list(Detection("player",p["confidence"],tuple(p["xyxy"])).floor_contact))
               for i,p in enumerate(observation["players"])] if observation else []
        timeline.append(dict(frame=f,time_seconds=f/video.fps,players=mapped,
                             player_boxes=boxes,alignment=alignment,status=status))
    rows=map_events(video,analysis,document,alignments)
    canvas=CourtCanvas()
    ok,png=cv2.imencode(".png",canvas.image)
    if not ok:raise RuntimeError("Cannot encode court background.")
    proxy=ensure_proxy(root,video,count,progress)
    data=dict(video=video.record(),frame_count=count,analyzed_frames=analysis.metadata["frames"] if analysis else 0,
              player_observation_frames=min(count,len(observations)),
              timeline=timeline,events=rows,reviews=document,court_transform=canvas.transform,
              court_background="data:image/png;base64,"+base64.b64encode(png).decode(),
              pipeline_outputs=str(analysis.directory) if analysis else None,
              status="Precomputed analysis; no live inference. R = reviewed, A = automatic. Preview is silent.")
    folder=chart.unique_directory(Path(root)/"outputs/integration/viewers",video.path.stem)
    chart.json_write(folder/"timeline.json",data)
    html=Path(__file__).with_name("demo_viewer.html").read_text(encoding="utf-8")
    payload=json.dumps(data,allow_nan=False).replace("<","\\u003c")
    html=html.replace("__DATA__",payload).replace("__VIDEO__",base64.b64encode(proxy.read_bytes()).decode())
    (folder/"viewer.html").write_text(html,encoding="utf-8")
    progress(f"Viewer ready: {sum(bool(r['players']) for r in timeline)}/{count} frames with mapped players")
    return DemoBundle(folder,data,rows,proxy)


def frame_ranges(frames):
    ranges=[]
    for f in sorted(set(frames)):
        if ranges and f==ranges[-1][1]+1:ranges[-1][1]=f
        else:ranges.append([f,f])
    return ranges


def mapping_coverage(data):
    timeline=data["timeline"]
    return dict(source_video_frames=data["frame_count"],
        player_observation_frames=data.get("player_observation_frames",data["analyzed_frames"]),
        player_detection_frames=sum(bool(t["player_boxes"]) for t in timeline),
        player_mapping_frames=sum(bool(t["players"]) for t in timeline),
        mapped_player_observations=sum(len(t["players"]) for t in timeline),
        valid_alignment_frames=sum(t["alignment"].get("valid",False) for t in timeline),
        unmapped_frame_ranges=frame_ranges(t["frame"] for t in timeline if not t["players"]),
        alignment_failure_ranges=frame_ranges(t["frame"] for t in timeline if not t["alignment"].get("valid",False)))


def final_summary_frame(data,rows,canvas):
    """A static end card, separate from the real video's frame timeline."""
    frame=np.full((600,1500,3),245,np.uint8)
    frame[60:,480:1020]=canvas.render(data["frame_count"]-1,{},rows)
    final_rows=[r for r in active_events(rows,data["frame_count"]-1) if r["mapping_status"]=="mapped"]
    counts=Counter(r["display_outcome"] if r["decision_frame"]<data["frame_count"] else "unknown" for r in final_rows)
    cv2.putText(frame,"CourtVision | Final cumulative shot chart",(35,37),0,.9,(30,30,30),2,cv2.LINE_AA)
    for y,text,color in [(145,f"Made: {counts['made']}",(35,127,8)),
                         (195,f"Missed: {counts['missed']}",(29,24,203)),
                         (245,f"Unknown / pending: {counts['unknown']}",(70,70,70))]:
        cv2.putText(frame,text,(40,y),0,.8,color,2,cv2.LINE_AA)
    coverage=mapping_coverage(data)
    for y,text in [(350,f"Mapped player frames: {coverage['player_mapping_frames']}/{data['frame_count']}"),
                   (385,f"Source video: {data['frame_count']/data['video']['fps']:.2f} seconds"),
                   (420,"Static summary; no additional inference")]:
        cv2.putText(frame,text,(40,y),0,.52,(45,45,45),1,cv2.LINE_AA)
    for y,text in [(160,"R = reviewed outcome"),(200,"A = automatic prediction"),
                   (260,"Green circle: Made"),(300,"Red X: Missed"),(340,"Gray diamond: Unknown")]:
        cv2.putText(frame,text,(1055,y),0,.6,(35,35,35),1,cv2.LINE_AA)
    return frame


def export_bundle(bundle,progress=print):
    data=bundle.data
    folder=chart.unique_directory(bundle.directory,"export")
    rows=bundle.rows
    fields=["shot_id","source","display_outcome","model_outcome","reviewed_outcome","superseded",
            "release_frame","decision_frame","location_frame","shooter_label","foot_x","foot_y",
            "court_x","court_y","mapping_status","exclusion_reason","outcome_source","reviewer",
            "prediction_id","source_video","video_sha256"]
    with (folder/"mapped_shots.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    chart.json_write(folder/"reviewed_shots.json",data["reviews"])
    canvas=CourtCanvas()
    final=canvas.render(data["frame_count"]-1,{},rows)
    final=cv2.copyMakeBorder(final,55,45,0,0,cv2.BORDER_CONSTANT,value=(245,245,245))
    cv2.putText(final,"Cumulative shot chart | R: reviewed, A: automatic",(10,25),0,.51,(30,30,30),1,cv2.LINE_AA)
    cv2.putText(final,"Green O: made | Red X: missed | Gray diamond: unknown",(8,620),0,.46,(30,30,30),1,cv2.LINE_AA)
    cv2.imwrite(str(folder/"shot_chart.png"),final)
    writer=VideoWriter(folder/"video_and_court.mp4",1500,600,data["video"]["fps"])
    cap=cv2.VideoCapture(str(bundle.proxy))
    summary_frames=max(1,round(5*data["video"]["fps"]))
    try:
        for f in range(data["frame_count"]):
            ok,left=cap.read()
            if not ok:raise ValueError(f"Proxy decode failed at {f}.")
            frame=np.full((600,1500,3),245,np.uint8)
            frame[60:,:960]=left
            frame[60:,960:]=canvas.render(f,data["timeline"][f],rows)
            cv2.putText(frame,f"CourtVision | {f/data['video']['fps']:.2f}s | Frame {f} | precomputed playback",(15,23),0,.6,(30,30,30),1,cv2.LINE_AA)
            cv2.putText(frame,"Green O made / red X missed / gray unknown | R reviewed / A automatic | blue: player feet",(15,48),0,.5,(30,30,30),1,cv2.LINE_AA)
            if not data["timeline"][f]["players"]:
                cv2.putText(frame,data["timeline"][f]["status"][:90],(15,585),0,.5,(0,210,255),1,cv2.LINE_AA)
            writer.write(frame)
            if (f+1)%150==0:progress(f"MP4 export: {f+1}/{data['frame_count']} frames")
        end_card=final_summary_frame(data,rows,canvas)
        cv2.imwrite(str(folder/"final_summary.png"),end_card)
        for _ in range(summary_frames):writer.write(end_card)
    finally:
        cap.release();writer.close()
    summary=dict(video=data["video"],playback_frames=data["frame_count"],analyzed_frames=data["analyzed_frames"],
        **mapping_coverage(data),
        static_summary_start_frame=data["frame_count"],static_summary_frames=summary_frames,
        static_summary_duration_seconds=summary_frames/data["video"]["fps"],
        exported_frames=data["frame_count"]+summary_frames,
        export_duration_seconds=(data["frame_count"]+summary_frames)/data["video"]["fps"],
        automatic_predictions=[r for r in rows if r["source"]=="automatic"],
        reviewed_events=[r for r in rows if r["source"]=="reviewed"],
        displayed_outcomes=dict(Counter(r["display_outcome"] if r['decision_frame']<data['frame_count'] else 'unknown' for r in active_events(rows,data["frame_count"]-1)
                                        if r["mapping_status"]=="mapped")),
        live_inference=False,audio=False,pipeline_outputs=data["pipeline_outputs"])
    chart.json_write(folder/"summary.json",summary)
    return folder,summary
