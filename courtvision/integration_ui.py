"""Notebook controls and the same callable workflow for kernels without widgets."""
from pathlib import Path
import json

import cv2

from . import camera_alignment as camera
from . import shot_chart as chart
from . import basic_detector as basic


class ShotChartSession:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.video = None
        self.analysis = None
        self.calibrations = []
        self.manual_locations = {}
        self.associations = []
        self.alignments = {}
        self.rows = []
        self.pending = None
        self.hoop_references = []
        self._controls = {}

    def _clear_mapping(self):
        self.alignments, self.rows = {}, []

    def select_video(self, path):
        video = chart.inspect_video(chart.project_path(self.root, path))
        self.video = video
        self.analysis, self.pending = None, None
        self.calibrations, self.associations, self.manual_locations = [], [], {}
        self.hoop_references = []
        self._clear_mapping()
        self._refresh_controls(reset_video=True)
        return video.record()

    def _need_video(self):
        if self.video is None:
            raise ValueError("Select a video in Section 2 first.")
        return self.video

    def _need_analysis(self):
        if self.analysis is None:
            raise ValueError("Run the existing team pipeline or load verified predictions in Section 4 first.")
        return self.analysis

    def run(self, model_path="best_custom.pt", config_path="configs/scoring_candidate_v1.json",
            *, detector_mode="custom", **options):
        self.analysis = None
        self.associations, self.manual_locations = [], {}
        self._clear_mapping()
        self.analysis = chart.run_analysis(self.root, self._need_video(), model_path, config_path,
                                           detector_mode=detector_mode, hoop_references=self.hoop_references, **options)
        self._refresh_controls()
        return chart.processing_summary([{"mapping_status": "excluded", "exclusion_reason": "not_mapped_yet",
                                           "predicted_outcome": chart.normalize_outcome(s["outcome"])}
                                          for s in self.analysis.shots])

    def add_hoop(self, box, reference_frame=0, *, confirmed=False, fixed_confirmed=False, **options):
        reference = basic.make_hoop_reference(self._need_video(), box, reference_frame, **options)
        saved = basic.save_hoop_reference(self.root, self.video, reference,
                                          confirmed=confirmed, fixed_confirmed=fixed_confirmed)
        self.hoop_references.append(saved)
        self._invalidate_analysis()
        self._refresh_controls()
        return saved

    def use_saved_hoop(self, path):
        reference = basic.load_hoop_reference(chart.project_path(self.root, path), self._need_video())
        self.hoop_references = [r for r in self.hoop_references if r["reference_id"] != reference["reference_id"]] + [reference]
        self._invalidate_analysis()
        return reference

    def _invalidate_analysis(self):
        self.analysis = None
        self.associations, self.manual_locations = [], {}
        self._clear_mapping()
        self._refresh_controls()

    def prepare_calibration(self, points, reference_frame, **options):
        self.pending = camera.make_calibration(self._need_video(), points, int(reference_frame), **options)
        return self.pending

    def use_saved_calibration(self, path):
        path = chart.project_path(self.root, path)
        cal = camera.load_reviewed_calibration(path, self._need_video())
        self.calibrations = [c for c in self.calibrations if c.identifier != cal.identifier] + [cal]
        self._clear_mapping()
        return cal

    def import_legacy(self, path, **options):
        self.pending = camera.legacy_candidate(self.root, chart.project_path(self.root, path),
                                               self._need_video(), **options)
        return self.pending

    def confirm_calibration(self, *, confirmed=False):
        if self.pending is None:
            raise ValueError("Preview a new or legacy calibration before confirming it.")
        saved = camera.save_reviewed_calibration(self.root, self._need_video(), self.pending, confirmed=confirmed)
        self.calibrations.append(saved)
        self.pending = None
        self._clear_mapping()
        self._refresh_controls()
        return saved

    def associate(self):
        self.associations = chart.associate_shots(self._need_analysis(), self.manual_locations)
        self._clear_mapping()
        return self.associations

    def confirm_location(self, shot_id, frame, x, y, *, confirmed=False):
        self._need_analysis()
        candidate = {**self.manual_locations, shot_id: dict(frame=frame, x=x, y=y, confirmed=confirmed)}
        associations = chart.associate_shots(self.analysis, candidate)
        self.manual_locations, self.associations = candidate, associations
        self._clear_mapping()

    def align(self, *, mode="dynamic", fixed_confirmed=False, diagnostic_frames=None, **options):
        video = self._need_video()
        self.associations = chart.associate_shots(self.analysis, self.manual_locations) if self.analysis else []
        targets = {r["location_frame"] for r in self.associations if r["location_frame"] is not None}
        last_frame = self.analysis.metadata["frames"]-1 if self.analysis else video.frames-1
        targets.update(diagnostic_frames if diagnostic_frames is not None else [0, last_frame])
        targets.update(c.reference_frame for c in self.calibrations)
        self.rows = []
        observations = self.analysis.observations if self.analysis else []
        self.alignments = camera.align_video(video, self.calibrations, targets, observations,
                                             mode=mode, fixed_confirmed=fixed_confirmed, **options)
        return self.alignments

    def map(self):
        self._need_analysis()
        if not self.associations and self.analysis.shots:
            self.associations = chart.associate_shots(self.analysis, self.manual_locations)
        self.rows = chart.map_shots(self.associations, self._need_video(), self.alignments)
        return self.rows

    def export(self, *, annotated_frame=None):
        self.map()
        return chart.export_results(self.root, self._need_video(), self._need_analysis(), self.rows,
                                     self.alignments, annotated_frame=annotated_frame)

    def preview_video(self, frame=0):
        import matplotlib.pyplot as plt
        image = chart.read_frame(self._need_video(), frame)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{self.video.path.name} — Frame {frame}, {frame/self.video.fps:.3f}s (original pixels)")
        ax.set_xlabel("x pixels")
        ax.set_ylabel("y pixels")
        fig.tight_layout()
        return fig

    def _widgets(self):
        try:
            import ipywidgets as widgets
            return widgets
        except ImportError:
            print("ipywidgets is unavailable in this kernel. Use the callable examples in each section, "
                  "or install ipywidgets in the selected notebook environment.")
            return None

    @staticmethod
    def _show_figure(fig):
        import matplotlib.pyplot as plt
        from IPython.display import display
        display(fig)
        plt.close(fig)

    def _button(self, widgets, text, callback, output):
        button = widgets.Button(description=text, layout=widgets.Layout(width="auto"))

        def execute(_):
            button.disabled = True
            with output:
                output.clear_output(wait=True)
                try:
                    callback()
                except Exception as exc:
                    print(f"{type(exc).__name__}: {exc}")
                finally:
                    button.disabled = False
        button.on_click(execute)
        return button

    def _refresh_controls(self, reset_video=False):
        if self.video:
            for name in ("reference", "segment_start", "segment_end", "diagnostic", "manual_frame",
                         "hoop_frame", "hoop_start", "hoop_end"):
                if name in self._controls:
                    self._controls[name].max = self.video.frames-1
            if reset_video and "segment_end" in self._controls:
                self._controls["segment_end"].value = self.video.frames-1
            if "saved" in self._controls:
                self._controls["saved"].options = [("Choose saved calibration", "")] + camera.discover_calibrations(self.root, self.video)
            if "hoop_saved" in self._controls:
                self._controls["hoop_saved"].options = [("Choose saved hoop reference", "")] + basic.discover_hoops(self.root, self.video)
            if reset_video and "hoop_end" in self._controls:
                self._controls["hoop_end"].value = min(299, self.video.frames-1)
        if "manual_shot" in self._controls:
            self._controls["manual_shot"].options = [s["shot_id"] for s in self.analysis.shots] if self.analysis else []

    def video_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        path = w.Text(placeholder="Project-relative or absolute video path", layout=w.Layout(width="95%"))
        upload = w.FileUpload(accept=".mp4,.mov,.avi,.mkv", multiple=False)

        def select(value):
            print("Reading video metadata and streaming SHA256; large files may take a moment.", flush=True)
            print(json.dumps(self.select_video(value), indent=2))
            self._show_figure(self.preview_video())

        def browse():
            try:
                import tkinter as tk
                from tkinter import filedialog
                window = tk.Tk()
                window.withdraw()
                try:
                    selected = filedialog.askopenfilename(title="Select basketball video",
                        filetypes=[("Basketball videos", "*.mp4 *.mov *.MOV *.avi *.mkv"), ("All files", "*.*")])
                finally:
                    window.destroy()
            except Exception as exc:
                raise RuntimeError("Desktop picker unavailable; paste the local path instead.") from exc
            if selected:
                path.value = selected
                select(selected)

        def use_upload():
            destination = chart.store_upload(upload.value, self.root)
            upload.value = {} if isinstance(upload.value, dict) else ()
            path.value = str(destination)
            select(destination)

        return w.VBox([w.HTML("<b>Local paths are preferred for large files.</b> Upload widgets buffer the uploaded file in RAM."),
                       path, w.HBox([self._button(w, "Use path", lambda: select(path.value), output),
                       self._button(w, "Choose local file", browse, output)]), upload,
                       self._button(w, "Use uploaded video", use_upload, output), output])

    def model_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        self._controls["detector_mode"] = w.Dropdown(options=[("A: Teammate Custom Model", "custom"),
                                                               ("B: Basic Demo (COCO + manual hoop)", "basic_demo")],
                                                      description="Detector:", layout=w.Layout(width="95%"))
        self._controls["model"] = w.Text(value="best_custom.pt", description="Checkpoint:", layout=w.Layout(width="95%"))
        self._controls["config"] = w.Dropdown(options=[("Existing rebound-review scorer", "configs/scoring_candidate_v1.json"),
                                                         ("Existing baseline scorer", "configs/pipeline.json")], description="Config:")
        self._controls["device"] = w.Text(value="cpu", description="Device:")

        def invalidate(_):
            self._invalidate_analysis()

        paths = {"custom": "best_custom.pt", "basic_demo": "notebooks/analytics/yolo11n.pt"}

        def mode_changed(change):
            paths[change["old"]] = self._controls["model"].value
            self._controls["model"].value = paths[change["new"]]
            invalidate(change)

        self._controls["detector_mode"].observe(mode_changed, names="value")

        for name in ("model", "config", "device"):
            self._controls[name].observe(invalidate, names="value")

        def validate():
            config = chart.load_config(self.root / self._controls["config"].value)
            model = chart.project_path(self.root, self._controls["model"].value)
            print("Required checkpoint:", model)
            print("Scoring:", config.get("scoring", "baseline"), "| inference:", config["inference"])
            if self._controls["detector_mode"].value == "basic_demo":
                detector = basic.BasicDetector(model, config["inference"]["confidence"],
                                                config["inference"]["image_size"], self._controls["device"].value)
                print("Basic aliases: person -> player, sports ball -> ball. Hoop is manually supplied.")
                print("Original checkpoint classes:", detector.original_names)
            else:
                print("Class map:", chart.check_model(model, config, self._controls["device"].value))
            print("Model SHA256:", chart.pipeline.sha256(model))
            print("Only the existing pipeline's geometric predictions are used.")

        return w.VBox([self._controls[n] for n in ("detector_mode", "model", "config", "device")] +
                      [self._button(w, "Validate model/config", validate, output), output])

    def hoop_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        maximum = self.video.frames-1 if self.video else 10000000
        for name, label, value in [("hoop_frame", "Ref frame:", 0), ("hoop_start", "Start:", 0),
                                    ("hoop_end", "End:", min(299, maximum))]:
            self._controls[name] = w.BoundedIntText(value=value, min=0, max=maximum, description=label)
        saved = self._controls["hoop_saved"] = w.Dropdown(options=[("Choose saved hoop reference", "")], layout=w.Layout(width="95%"))
        box = w.Text(placeholder="[x1,y1,x2,y2] original pixels: tight rim, not entire backboard", layout=w.Layout(width="95%"))
        tracking = w.Text(placeholder="Optional rigid backboard patch [x1,y1,x2,y2]; blank previews a default patch", layout=w.Layout(width="95%"))
        mode = w.Dropdown(options=[("Track rim/backboard template", "tracked"), ("Verified fixed camera segment", "fixed")])
        confirmed = w.Checkbox(description="I checked the rim and the rigid backboard patch (tracked mode)")
        stationary = w.Checkbox(description="Fixed only: I verified no camera movement throughout this segment")
        preview_key = [None]

        def key():
            return (self._need_video().sha256, box.value, tracking.value, mode.value,
                    *(self._controls[n].value for n in ("hoop_frame", "hoop_start", "hoop_end")))

        def reference():
            return basic.make_hoop_reference(self._need_video(), json.loads(box.value),
                self._controls["hoop_frame"].value, start_frame=self._controls["hoop_start"].value,
                end_frame=self._controls["hoop_end"].value, mode=mode.value,
                tracking_box=json.loads(tracking.value) if tracking.value.strip() else None)

        def preview():
            self._show_figure(basic.hoop_figure(self._need_video(), reference()))
            preview_key[0] = key()
            confirmed.value = stationary.value = False

        def picker():
            box.value = json.dumps(basic.select_hoop(self._need_video(), self._controls["hoop_frame"].value))
            preview()

        def pick_tracking():
            tracking.value = json.dumps(basic.select_hoop(self._need_video(), self._controls["hoop_frame"].value,
                                                          title="drag rigid BACKBOARD texture patch"))
            preview()

        def activate():
            if preview_key[0] != key():
                raise ValueError("Preview the current hoop box, frame and segment before confirming.")
            ref = self.add_hoop(json.loads(box.value), self._controls["hoop_frame"].value,
                start_frame=self._controls["hoop_start"].value, end_frame=self._controls["hoop_end"].value,
                mode=mode.value, confirmed=confirmed.value, fixed_confirmed=stationary.value,
                tracking_box=json.loads(tracking.value) if tracking.value.strip() else None)
            print("Saved:", ref["path"])
            print("Active hoop segments:", [(r["start_frame"],r["end_frame"],r["mode"]) for r in self.hoop_references])

        def load():
            if not saved.value:
                raise ValueError("Choose a saved hoop reference.")
            ref = self.use_saved_hoop(saved.value)
            self._show_figure(basic.hoop_figure(self.video, ref))
            print("Active hoop segments:", [(r["start_frame"],r["end_frame"],r["mode"]) for r in self.hoop_references])

        def clear():
            self.hoop_references = []
            self._invalidate_analysis()
            print("Cleared active hoop references; saved files remain available.")

        self._refresh_controls()
        return w.VBox([w.HTML("<b>Basic Mode only.</b> Add references covering every processed frame. Tracking failure requires a new reference; court calibration is separate."),
            saved, self._button(w, "Load saved hoop", load, output),
            w.HBox([self._controls[n] for n in ("hoop_frame", "hoop_start", "hoop_end")]), mode,
            self._button(w, "Show hoop reference frame", lambda: self._show_figure(self.preview_video(self._controls["hoop_frame"].value)), output),
            box, w.HBox([self._button(w, "Draw rim box (desktop)", picker, output),
                         self._button(w, "Preview hoop box", preview, output)]),
            tracking, self._button(w, "Draw backboard patch (optional)", pick_tracking, output),
            confirmed, stationary, self._button(w, "Confirm and save hoop", activate, output),
            self._button(w, "Clear active hoops", clear, output), output])

    def analysis_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        full = w.Checkbox(value=False, description="Complete video from Frame 0")
        limit = w.BoundedIntText(value=300, min=1, max=10000000, description="Frame limit:")
        cache = w.Text(placeholder="Optional folder containing shots.json, observations.json, metadata.json", layout=w.Layout(width="95%"))
        reuse = w.Checkbox(value=True, description="Reuse compatible saved predictions")
        crops = w.Checkbox(value=True, description="Basic only: high-resolution ball crops (slower)")

        def changed(_):
            self.analysis = None
            self.associations, self.manual_locations = [], {}
            self._clear_mapping()
            limit.disabled = full.value
        for control in (full, limit, cache, reuse, crops):
            control.observe(changed, names="value")

        def run():
            if "model" not in self._controls:
                raise ValueError("Initialize Section 3 controls first, or call app.run(...).")
            print(self.run(self._controls["model"].value, self._controls["config"].value,
                           detector_mode=self._controls["detector_mode"].value,
                           device=self._controls["device"].value, max_frames=None if full.value else limit.value,
                           cache_directory=cache.value.strip() or None, reuse=reuse.value,basic_ball_crops=crops.value))
            print("Predictions:", self.analysis.directory)
            self.show_predictions()

        return w.VBox([full, limit, crops, cache, reuse, self._button(w, "Run Analysis", run, output), output])

    def show_predictions(self):
        import pandas as pd
        from IPython.display import display
        if self.analysis is None:
            print("No analysis yet. Choose Custom Model or Basic Demo with confirmed hoop references.")
            return
        display(pd.DataFrame(self.analysis.shots))
        if self.analysis.metadata.get("detector_mode") == "basic_demo":
            path = self.analysis.directory/"basic_diagnostics.json"
            diagnostics = json.loads(path.read_text(encoding="utf-8"))
            print("Basic detections:", diagnostics["base_detection_counts"], "| events:", diagnostics["shot_count"])
            if "merged_ball_frames" in diagnostics:
                print("Ball frames: full-frame",len(diagnostics["base_ball_frames"]),
                      "| after crops",len(diagnostics["merged_ball_frames"]),
                      "| observed by tracker",len(diagnostics["tracked_observed_ball_frames"]))
                print("Observed continuity:",diagnostics["ball_continuity"]["tracked_observed"])
            if not self.analysis.shots:
                print("Zero events:", diagnostics["zero_event_reason"], "An empty chart does not prove shot detection.")

    def calibration_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        maximum = self.video.frames-1 if self.video else 10000000
        for name, label, value in [("reference", "Ref frame:", 0), ("segment_start", "Start:", 0), ("segment_end", "End:", maximum)]:
            self._controls[name] = w.BoundedIntText(value=value, min=0, max=maximum, description=label)
        saved = self._controls["saved"] = w.Dropdown(options=[("Choose saved calibration", "")], layout=w.Layout(width="95%"))
        points = w.Textarea(placeholder="[[Ax,Ay],[Bx,By],[Cx,Cy],[Dx,Dy]] in ORIGINAL pixels", layout=w.Layout(width="95%"))
        view = w.Dropdown(options=[("Select court geometry", ""), ("Verified FIBA-style half court", "half_court"),
                                  ("Full court / nonstandard (unsupported)", "unsupported")])
        confirmed = w.Checkbox(value=False, description="I checked physical landmarks, dimensions and overlay")
        form_key = [None]

        def key():
            return (points.value, view.value, *(self._controls[n].value for n in ("reference", "segment_start", "segment_end")))

        def preview():
            self.prepare_calibration(json.loads(points.value), self._controls["reference"].value,
                                     start_frame=self._controls["segment_start"].value,
                                     end_frame=self._controls["segment_end"].value, court_view=view.value)
            confirmed.value = False
            form_key[0] = key()
            self._show_figure(camera.calibration_figure(self.video, self.pending))

        def picker():
            points.value = json.dumps(camera.select_landmarks(self._need_video(), self._controls["reference"].value))
            preview()

        def load():
            if not saved.value:
                raise ValueError("Choose a saved calibration first.")
            _, metadata = camera.load_calibration(saved.value)
            if metadata.get("verified") and metadata.get("video_sha256"):
                cal = self.use_saved_calibration(saved.value)
                print("Activated verified anchor", cal.reference_frame, "segment", cal.metadata["start_frame"], cal.metadata["end_frame"])
            else:
                cal = self.import_legacy(saved.value)
                print("Legacy geometry is a candidate only. Preview and confirm before using it.")
            points.value = json.dumps(cal.metadata["source_points"])
            for control, field in [("reference", "reference_frame"), ("segment_start", "start_frame"), ("segment_end", "end_frame")]:
                self._controls[control].value = cal.metadata[field]
            view.value = "half_court"
            confirmed.value = False
            form_key[0] = key()
            self._show_figure(camera.calibration_figure(self.video, cal))

        def save():
            if form_key[0] != key():
                raise ValueError("Calibration settings changed. Preview again before saving.")
            cal = self.confirm_calibration(confirmed=confirmed.value)
            print("Saved new anchor:", cal.metadata["matrix_path"])
            print("Active anchors:", [(c.reference_frame, c.metadata["start_frame"], c.metadata["end_frame"]) for c in self.calibrations])

        def clear():
            self.calibrations, self.pending = [], None
            self._clear_mapping()
            print("Active anchors cleared in this session; saved files are unchanged.")

        self._refresh_controls()
        return w.VBox([saved, self._button(w, "Load selected calibration", load, output), view,
                       w.HBox([self._controls[n] for n in ("reference", "segment_start", "segment_end")]),
                       self._button(w, "Show reference frame", lambda: self._show_figure(self.preview_video(self._controls["reference"].value)), output),
                       points, w.HBox([self._button(w, "Click A/B/C/D (desktop)", picker, output),
                                       self._button(w, "Preview calibration", preview, output)]),
                       confirmed, self._button(w, "Confirm and save new anchor", save, output),
                       self._button(w, "Clear active anchors", clear, output), output])

    def alignment_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        mode = w.Dropdown(options=[("Dynamic: track in both directions", "dynamic"), ("Fixed: confirmed segment only", "fixed")])
        confirmed = w.Checkbox(value=False, description="Fixed mode: I verified no camera movement within each segment")
        diagnostic = self._controls["diagnostic"] = w.BoundedIntText(value=0, min=0, max=self.video.frames-1 if self.video else 10000000, description="Inspect frame:")

        def align():
            self._need_video()
            if self.analysis is None:
                print("Alignment diagnostics only: no model predictions or player/ball masks are available.")
            last_frame = self.analysis.metadata["frames"]-1 if self.analysis else self.video.frames-1
            records = self.align(mode=mode.value, fixed_confirmed=confirmed.value,
                                 diagnostic_frames=[0, last_frame, diagnostic.value])
            print("Requested frames:", len(records), "| valid:", sum(r["valid"] for r in records.values()))
            self._show_figure(camera.alignment_figure(self.video, self.calibrations, records, diagnostic.value))
        return w.VBox([mode, confirmed, diagnostic, self._button(w, "Align camera / inspect", align, output), output])

    def association_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        shot = self._controls["manual_shot"] = w.Dropdown(options=[], description="Shot:", layout=w.Layout(width="95%"))
        frame = self._controls["manual_frame"] = w.BoundedIntText(value=0, min=0, max=self.video.frames-1 if self.video else 10000000, description="Frame:")
        x, y = w.FloatText(description="Foot x:"), w.FloatText(description="Foot y:")
        confirm = w.Checkbox(value=False, description="I visually confirmed this shooter's ground-contact point")

        def show():
            import pandas as pd
            from IPython.display import display
            self._need_analysis()
            if not self.associations:
                self.associations = chart.associate_shots(self.analysis, self.manual_locations)
            display(pd.DataFrame(self.associations))

        def manual():
            self.confirm_location(shot.value, frame.value, x.value, y.value, confirmed=confirm.value)
            print("Manual location recorded separately from the predicted outcome. Rerun camera alignment and mapping.")
            show()
        self._refresh_controls()
        return w.VBox([self._button(w, "Inspect associations", show, output), shot, frame,
                       self._button(w, "Preview location frame", lambda: self._show_figure(self.preview_video(frame.value)), output),
                       w.HBox([x, y]), confirm, self._button(w, "Confirm manual location", manual, output), output])

    def chart_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()

        def show():
            import pandas as pd
            from IPython.display import display
            rows = self.map()
            self._show_figure(chart.draw_shot_chart(rows))
            display(pd.DataFrame(rows, columns=chart.CSV_FIELDS))
            print(chart.processing_summary(rows))
        return w.VBox([self._button(w, "Generate 2D Shot Chart", show, output), output])

    def export_controls(self):
        w = self._widgets()
        if w is None:
            return None
        output = w.Output()
        annotation = w.IntText(value=-1, description="Frame PNG:")

        def export():
            folder, summary = self.export(annotated_frame=None if annotation.value < 0 else annotation.value)
            print("Exports:", folder)
            print(json.dumps({k: summary[k] for k in ("shots_predicted", "shots_mapped", "shots_excluded", "exclusion_reasons")}, indent=2))
        return w.VBox([w.HTML("Optional annotated source frame: -1 disables it."), annotation,
                       self._button(w, "Export results", export, output), output])

    def summary(self):
        if self.analysis is None:
            print("No inference has been run. Select a compatible checkpoint and use Run Analysis.")
        else:
            print(json.dumps(chart.processing_summary(self.map()), indent=2))
            print("Pipeline:", self.analysis.directory)
            print("Scoring:", self.analysis.metadata.get("scoring_mode", "baseline"))
        print("One reviewed half court per segment. Cuts/failed alignments and ambiguous shooters are excluded.")
        print("Geometric scoring accuracy, biomechanical release timing and arbitrary-video accuracy are not established by this integration.")
