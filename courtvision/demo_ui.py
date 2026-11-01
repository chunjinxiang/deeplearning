"""Final notebook dashboard over the existing analysis/calibration components."""
from pathlib import Path
from collections import Counter
import html
import json
import os

from . import shot_chart as chart, basic_detector as basic, camera_alignment as camera
from . import demo_viewer as viewer
from .integration_ui import ShotChartSession


def embedded_viewer(bundle):
    source=html.escape((bundle.directory/"viewer.html").read_text(encoding="utf-8"),quote=True)
    return '<iframe title="CourtVision viewer" style="width:100%;height:1000px;border:0" srcdoc="'+source+'"></iframe>'


def compatible_analyses(root, video):
    """Return verified outputs for this exact video, longest prefix first."""
    candidates=[]
    for path in (Path(root)/"outputs/integration").rglob("metadata.json"):
        try:
            m=json.loads(path.read_text(encoding="utf-8"))
            if m.get("hashes",{}).get("video")==video.sha256:
                candidates.append((m["frames"],path.stat().st_mtime,path,m))
        except (ValueError,KeyError,OSError):
            continue
    for _,_,path,m in sorted(candidates,key=lambda x:x[:2],reverse=True):
        try:
            if "basic_demo" in m:
                identity=m["basic_demo"]["identity"]
                if (identity["pipeline_revision"]!=chart.pipeline_revision()
                        or identity["adapter_sha256"]!=chart.pipeline.sha256(basic.__file__)):
                    continue
                for ref in identity["references"]:basic.validate_reference(ref,video)
                model=Path(m["model"])
                if model.is_file() and basic._identity(video,model,m["config"],identity["device"],
                        m["frames"],identity["references"],identity["ball_crop_recovery"]["enabled"])!=identity:
                    continue
                yield basic._load(path.parent,video,m["hashes"]["model"],m["config"],m["frames"],identity)
            else:
                model=Path(m["model"])
                if model.is_file() and chart.pipeline.sha256(model)!=m["hashes"]["model"]:continue
                yield chart.load_analysis(path.parent,video,m["hashes"]["model"],m["config"],m["frames"])
        except (ValueError,KeyError,OSError,TypeError):
            continue


class DemoSession(ShotChartSession):
    def __init__(self,root):
        super().__init__(root)
        self.bundle=None
        self.reviews=None
        self.settings=dict(model_path="notebooks/analytics/yolo11n.pt",config_path="configs/pipeline.json",
                           detector_mode="basic_demo",device="cpu",max_frames=300,basic_ball_crops=True)
        self.playback_frames=300
        self.alignment_mode="dynamic"
        self.fixed_confirmed=False
        self.reload_messages=[]

    def _clear_mapping(self):
        super()._clear_mapping()
        self.bundle=None
        if hasattr(self,"_viewer_output"):
            self._viewer_output.clear_output(wait=False)

    def select_video(self,path):
        record=super().select_video(path)
        self.reload_messages=[]
        result=next(compatible_analyses(self.root,self.video),None)
        self.settings=dict(model_path="notebooks/analytics/yolo11n.pt",config_path="configs/pipeline.json",
                           detector_mode="basic_demo",device="cpu",max_frames=min(300,self.video.frames),basic_ball_crops=True)
        if result:
            m=result.metadata;identity=m.get("basic_demo",{}).get("identity",{})
            self.settings.update(model_path=m["model"],detector_mode="basic_demo" if identity else "custom",
                                 device=identity.get("device","cpu"),max_frames=m["frames"],
                                 basic_ball_crops=identity.get("ball_crop_recovery",{}).get("enabled",True))
            for config in (self.root/"configs").glob("*.json"):
                try:
                    if chart.load_config(config)==m["config"]:
                        self.settings["config_path"]=str(config.relative_to(self.root));break
                except (ValueError,KeyError,TypeError):pass
            else:
                folder=chart.unique_directory(self.root/"outputs/integration/restored_configs","config")
                chart.json_write(folder/"pipeline.json",m["config"])
                self.settings["config_path"]=str(folder/"pipeline.json")
            self.hoop_references=identity.get("references",[])
            self.reload_messages.append(f"Restored verified analysis: {m['frames']} frames, {len(result.shots)} model events.")
        else:
            self.reload_messages.append("No compatible analysis found; Run Analysis uses the selected model/config.")
            for _,path in basic.discover_hoops(self.root,self.video):
                try:self.hoop_references.append(basic.load_hoop_reference(path,self.video))
                except (ValueError,KeyError,OSError):pass
        anchors={}
        for label,path in camera.discover_calibrations(self.root,self.video):
            if label.startswith("Verified:"):
                cal=camera.load_reviewed_calibration(path,self.video)
                key=(cal.reference_frame,cal.metadata["start_frame"],cal.metadata["end_frame"])
                previous=anchors.get(key)
                if previous is None or Path(path).stat().st_mtime>Path(previous.metadata["matrix_path"]).stat().st_mtime:
                    anchors[key]=cal
        self.calibrations=list(anchors.values())
        self.reviews=viewer.load_reviews(self.root,self.video)
        self.playback_frames=self.settings["max_frames"]
        self.alignment_mode="dynamic";self.fixed_confirmed=False
        profile=self.root/"outputs/integration/demo_profiles"/(self.video.sha256+".json")
        if profile.exists():
            saved=json.loads(profile.read_text(encoding="utf-8"))
            if saved.get("video_sha256")==self.video.sha256:
                self.playback_frames=min(self.video.frames,saved.get("playback_frames",self.playback_frames))
                self.alignment_mode=saved.get("alignment_mode","dynamic")
                self.fixed_confirmed=saved.get("fixed_confirmed",False) is True
        self._sync_dashboard()
        self.analysis=result
        self._refresh_controls()
        self.reload_messages.append(f"Restored {len(self.calibrations)} reviewed court anchors, {len(self.hoop_references)} hoop references, {len(self.reviews['events'])} reviewed shots.")
        if not self.calibrations:self.reload_messages.append("Court mapping needs an initial calibration under Setup. Video playback remains available.")
        return {**record,"reload":self.reload_messages}

    def _sync_dashboard(self):
        pairs={"model":"model_path","config":"config_path","detector_mode":"detector_mode","device":"device"}
        for control,key in pairs.items():
            if control in self._controls:
                widget=self._controls[control];value=self.settings[key]
                if control=="config" and value not in [v for _,v in widget.options]:
                    widget.options=tuple(widget.options)+(("Restored saved config",value),)
                widget.value=value
        # Mode observers can select a default model, so restore the saved path last.
        if "model" in self._controls:self._controls["model"].value=self.settings["model_path"]
        for control,value in (("demo_count",self.settings["max_frames"]),("playback_count",self.playback_frames),
                              ("demo_mode",self.alignment_mode),("demo_fixed",self.fixed_confirmed),
                              ("demo_crops",self.settings["basic_ball_crops"])):
            if control in self._controls:self._controls[control].value=value

    def analyze(self,*,force=False,progress=print):
        self._need_video()
        options=self.settings
        if type(options["max_frames"]) is not int or options["max_frames"]<1:
            raise ValueError("Analyze frames must be a positive integer.")
        if self.analysis is not None:
            m=self.analysis.metadata;identity=m.get("basic_demo",{}).get("identity",{})
            model=chart.project_path(self.root,options["model_path"])
            compatible=(m["frames"]==min(options["max_frames"],self.video.frames)
                and m["config"]==chart.load_config(chart.project_path(self.root,options["config_path"]))
                and options["detector_mode"]==("basic_demo" if identity else "custom")
                and ((model.is_file() and chart.pipeline.sha256(model)==m["hashes"]["model"])
                     or (not model.is_file() and model==Path(m['model']))))
            if identity:
                compatible=compatible and identity["device"]==options["device"] and identity["references"]==self.hoop_references and identity["ball_crop_recovery"]["enabled"]==options["basic_ball_crops"]
            if not compatible:self._invalidate_analysis()
        if self.analysis is not None and not force:
            progress(f"Using verified saved analysis: {self.analysis.directory}")
            viewer.complete_player_observations(self.root,self.video,self.analysis,self.playback_frames,
                device=options["device"],infer_missing=True,progress=progress)
            return self.analysis
        self.run(options["model_path"],options["config_path"],detector_mode=options["detector_mode"],
                 max_frames=options["max_frames"],device=options["device"],reuse=not force,
                 basic_ball_crops=options["basic_ball_crops"],progress=progress)
        viewer.complete_player_observations(self.root,self.video,self.analysis,self.playback_frames,
            device=options["device"],infer_missing=True,progress=progress)
        return self.analysis

    def view(self,progress=print):
        video=self._need_video()
        observations=(viewer.complete_player_observations(self.root,video,self.analysis,self.playback_frames,
            device=self.settings["device"],progress=progress) if self.analysis else None)
        self.bundle=viewer.prepare_bundle(self.root,video,self.analysis,self.calibrations,
            self.reviews or viewer.empty_reviews(video),frame_count=self.playback_frames,
            mode=self.alignment_mode,fixed_confirmed=self.fixed_confirmed,player_observations=observations,progress=progress)
        folder=self.root/"outputs/integration/demo_profiles";folder.mkdir(parents=True,exist_ok=True)
        chart.json_write(folder/(video.sha256+".json"),dict(video_sha256=video.sha256,
            playback_frames=self.playback_frames,alignment_mode=self.alignment_mode,fixed_confirmed=self.fixed_confirmed))
        return self.bundle

    def import_reviews(self,path_or_document):
        document=(json.loads(Path(path_or_document).read_text(encoding="utf-8"))
                  if isinstance(path_or_document,(str,Path)) else path_or_document)
        path=viewer.save_reviews(self.root,self._need_video(),document)
        self.reviews=document;self._clear_mapping()
        return path

    def export_demo(self,progress=print):
        if self.bundle is None:self.view(progress=progress)
        return viewer.export_bundle(self.bundle,progress=progress)

    def dashboard(self):
        from IPython.display import display,HTML,FileLink
        w=self._widgets()
        if w is None:return None
        model=self.model_controls();hoop=self.hoop_controls();calibration=self.calibration_controls()
        output=w.Output();screen=w.Output()
        self._viewer_output=screen
        count=self._controls["demo_count"]=w.IntText(value=300,description="Scoring frames:",style={"description_width":"initial"})
        playback=self._controls["playback_count"]=w.IntText(value=300,description="Playback frames:",style={"description_width":"initial"})
        crops=self._controls["demo_crops"]=w.Checkbox(value=True,description="Existing Basic ball crop recovery")
        mode=self._controls["demo_mode"]=w.Dropdown(options=[("Dynamic camera alignment","dynamic"),("Confirmed fixed segment","fixed")])
        fixed=self._controls["demo_fixed"]=w.Checkbox(description="I verified the camera is fixed throughout the calibration segment")
        force=w.Checkbox(description="Reanalyze instead of reusing compatible saved outputs")
        def collect():
            self.settings.update(model_path=self._controls["model"].value,config_path=self._controls["config"].value,
                detector_mode=self._controls["detector_mode"].value,device=self._controls["device"].value,
                max_frames=count.value,basic_ball_crops=crops.value)
            self.playback_frames=playback.value;self.alignment_mode=mode.value;self.fixed_confirmed=fixed.value
        def invalidate_analysis(_):self._invalidate_analysis()
        count.observe(invalidate_analysis,names="value");crops.observe(invalidate_analysis,names="value")
        def invalidate_view(_):self.bundle=None
        for control in (playback,mode,fixed):control.observe(invalidate_view,names="value")
        def analyze():
            collect();result=self.analyze(force=force.value)
            print(f"Scoring results: {len(result.observations)} frames; model outcomes:",dict(Counter(s['outcome'] for s in result.shots)))
            print(f"Real player observations cover all {self.playback_frames} playback frames.")
            print("Use View Results. Unknown events remain unknown unless separately reviewed.")
        def show():
            collect();bundle=self.view()
            with screen:
                screen.clear_output(wait=True)
                display(HTML(embedded_viewer(bundle)))
            print("Standalone viewer (open locally in Edge/Chrome if notebook blocks embedded playback):",bundle.directory/"viewer.html")
            display(FileLink(Path(os.path.relpath(bundle.directory/"viewer.html",Path.cwd())).as_posix()))
        upload=w.FileUpload(accept=".json",multiple=False)
        def import_review():
            entries=list(upload.value.values()) if isinstance(upload.value,dict) else list(upload.value)
            if len(entries)!=1:raise ValueError("Upload the reviews.json downloaded from this video viewer.")
            document=json.loads(bytes(entries[0]["content"]).decode("utf-8"))
            print("Saved separate review labels:",self.import_reviews(document))
            print("Click View Results to refresh, or Export to rebuild and export.")
        def export():
            collect();folder,summary=self.export_demo()
            print("Exported:",folder)
            print("Automatic model events:",len(summary["automatic_predictions"]),"| separate reviewed events:",len(summary["reviewed_events"]))
            for name in ("video_and_court.mp4","shot_chart.png","final_summary.png","mapped_shots.csv","reviewed_shots.json","summary.json"):
                display(FileLink(Path(os.path.relpath(folder/name,Path.cwd())).as_posix()))
        calibration_help=w.HTML("Choose a half court and segment, then select the four physical paint corners: "
            "<b>A</b> left baseline, <b>B</b> left free-throw, <b>C</b> right free-throw, <b>D</b> right baseline "
            "(left/right in the 2D court, not the camera image). Use the basketball markings, not overlapping sport lines. "
            "Preview the rectified overlay, confirm it, and save the anchor. Coordinates use original video pixels.")
        setup=w.Accordion(children=[model,hoop,w.VBox([calibration_help,calibration]),w.VBox([count,playback,crops,mode,fixed,force])],selected_index=None)
        for i,title in enumerate(("Model / mode (Basic Demo or Custom)","Initial hoop reference (Basic Demo)","Initial court calibration", "Analysis / playback scope")):setup.set_title(i,title)
        self._sync_dashboard()
        return w.VBox([self.video_controls(),w.HBox([self._button(w,"Run Analysis",analyze,output),self._button(w,"View Results",show,output),self._button(w,"Export MP4 + PNG + CSV",export,output)]),
            output,screen,w.HTML("<b>Optional:</b> import the viewer's downloaded review JSON to persist labels and include them in exports."),
            upload,self._button(w,"Import reviewed shots",import_review,output),setup])
