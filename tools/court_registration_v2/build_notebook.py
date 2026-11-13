"""Build the court calibration and homography validation research notebook."""
from pathlib import Path
import sys
import inspect
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[2]

def main():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(inspect.cleandoc(s)))
    def code(s):cells.append(nbf.v4.new_code_cell(inspect.cleandoc(s)))
    md('''# 12 - Court Calibration and Homography Validation
    Human annotation and checked geometry only. A one-basket **view** does not prove a
    physically single-basket **venue**. Keep layout and dimensions unknown without evidence.
    Hidden features remain in the general schema without being declared nonexistent.
    No training, model loading, historical dataset changes or automatic label verification.''')
    md('''## 1. Imports and project paths
    Use the project's `.venv` kernel, from the project root or this notebook's directory.''')
    code('''from pathlib import Path
    import sys
    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "courtvision/court_registration_v2/core.py").is_file()), None)
    if ROOT is None:
        raise RuntimeError("Open this notebook inside CourtVision.")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import cv2
    import matplotlib.pyplot as plt
    from courtvision.court_registration_v2.core import (
        DATA, read_json, read_image, empty_annotation, template, overlay,
        save_png, write_json, digest, validate)
    from courtvision.court_registration_v2.half_court import (
        half_court_template, calibrate_half_court, view_settings, feature_groups)
    OUTPUT = ROOT / "outputs/court_registration_v2/half_court_notebook"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("Project:", ROOT, "| No model loaded")''')
    md('''## 2. Select one real image and physical basket
    The pilot worklist references the original IMG_3110 frame. Selecting an end is a view
    setting, not confirmation of its physical identity.''')
    code('''WORKLIST = DATA / "manifests/phase2_pilot_img3110.json"
    IMAGE_INDEX = 0
    SELECTED_END = "end_0"
    V2_ANNOTATION_PATH = None
    entry = read_json(WORKLIST)["images"][IMAGE_INDEX]
    image = read_image(entry["path"])
    assert digest(entry["path"]) == entry["sha256"]
    assert image.shape[:2] == (entry["height"], entry["width"])
    print(entry["path"])
    print("Court:", entry["court_id"], "| recording:", entry["recording_id"], "| frame:", entry["frame_index"])
    print("Native resolution:", image.shape[1], "x", image.shape[0])
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); ax.axis("off"); plt.show()''')
    md('''## 3. Read labels without promoting drafts
    Saved labels take precedence. If only an autosaved draft exists it may be displayed,
    but never accepted for calibration. Do not rename physical IDs when the camera moves.

    Pilot proposal, **awaiting human confirmation**: end_0 = dark-blue padded basket;
    side_0 = physical foreground side in this frame; side_1 = wall/greenery side.
    Record permanent venue anchors. This supersedes earlier Phase 2 guidance that reversed
    these sides; it does not automatically correct or verify any labels.''')
    code('''label_path = ROOT / V2_ANNOTATION_PATH if V2_ANNOTATION_PATH else DATA / "annotations" / (entry["image_id"] + ".json")
    draft_path = DATA / "drafts" / (entry["image_id"] + ".json")
    saved_label = label_path.is_file()
    annotation = read_json(label_path) if saved_label else empty_annotation(entry)
    if not saved_label and not V2_ANNOTATION_PATH and draft_path.exists():
        draft = read_json(draft_path)
        if draft.get("base_sha256") is None:
            annotation = draft["document"]
    validate(annotation, check_image=True)
    if annotation["image"] != entry:
        raise ValueError("Annotation provenance differs from the selected image.")
    print("Saved annotation:", saved_label, "| review:", annotation["review_status"])
    print("Orientation:", annotation["orientation"])
    print("Physical venue:", annotation.get("venue", {"layout": "unknown"}))
    print("View:", view_settings(annotation))
    groups = feature_groups("single_basket", SELECTED_END)
    for group, keys in groups.items():
        print(group, ":", ", ".join(keys))''')
    md('''## 4. Half-court reference definition, without invented dimensions
    Unknown is a valid annotation state and supplies no metric points. Official definitions
    do not establish venue conformity. Custom geometry needs explicit measured parameters
    and evidence; never fill unknown values with standard defaults.

    The view preserves canonical x/y and selected-end identities, including end_1 coordinates.
    Its midpoint crop is only a reference display extent, **not a measured boundary** of a
    physically single-basket venue. Opposite-basket, centerline and center-circle features are hidden.''')
    code('''court = annotation["court"]
    base_template = template(court["standard"], dimensions=court.get("dimensions_m"), evidence=court.get("evidence"))
    selected_template = half_court_template(base_template, SELECTED_END)
    print("Definition:", base_template["template_id"], "| venue dimensions:", court["dimensions_status"])
    print("Selected-end metric points:", len(selected_template["points"]))
    print("Reference extent:", selected_template["scope"]["extent_kind"])''')
    md('''## 5. Validate before fitting
    Require saved, reviewed labels, confirmed physical orientation, verified venue dimensions,
    matching marking edges and at least four non-collinear named floor points. Rim/backboard
    are context only. Reject insufficient/degenerate fits, weak RANSAC consensus, a horizon
    crossing the view, and conflicts with confirmed lines. Thresholds are native pixels.
    There is no automatic legacy-unit-square fallback.''')
    code('''metric_result = None
    try:
        if not saved_label:
            raise ValueError("Setup required: save and review a v2 annotation; an autosaved draft is not calibration input.")
        metric_result, selected_template = calibrate_half_court(
            annotation, base_template, SELECTED_END, threshold_px=4.0, max_line_error_px=12.0)
        print("Named inliers:", metric_result["inlier_count"], "/", metric_result["total_points"])
    except ValueError as error:
        print("Metric calibration unavailable:", error)''')
    md('''## 6. Visualize selected-end projection or unverified pixels
    With valid setup, project the half-court reference. Otherwise draw existing pixels with
    their current IDs, explicitly unverified; never infer hidden coordinates or metric geometry.''')
    code('''projected = overlay(image, selected_template, metric_result) if metric_result else image.copy()
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(cv2.cvtColor(projected, cv2.COLOR_BGR2RGB))
    shown = {k for keys in groups.values() for k in keys}
    for key, feature in annotation["features"].items():
        if key not in shown or not feature["pixels"]:
            continue
        xs, ys = zip(*feature["pixels"])
        ax.plot(xs, ys, "o-", color="lime" if feature["confirmed"] else "orange", markersize=4)
        ax.annotate(key, feature["pixels"][0], color="black", fontsize=7,
                    bbox={"facecolor": "white", "alpha": .75, "pad": 1})
    ax.set_title("Checked half-court reference projection" if metric_result else "UNVERIFIED annotation pixels — calibration blocked")
    ax.axis("off"); fig.tight_layout()
    fig.savefig(OUTPUT / (entry["image_id"] + "_review.png"), dpi=140); plt.show()
    if metric_result:
        save_png(OUTPUT / (entry["image_id"] + "_projection.png"), projected)
        write_json(OUTPUT / (entry["image_id"] + "_quality.json"), metric_result)''')
    md('''## 7. Interpret quality honestly
    Four points can fit almost exactly despite wrong physical identities/dimensions. Additional
    points and independent lines can expose inconsistency. Residuals and a finite projection
    do not establish metric accuracy or reliability outside the paint.''')
    code('''if metric_result:
        for key in ["ids", "quality", "mean_inlier_error_px", "max_inlier_error_px",
                    "image_hull_fraction", "normalized_design_condition", "separate_line_checks", "warning"]:
            print(key, ":", metric_result[key])
    else:
        print("No homography computed. Keep unknown dimensions and unreviewed labels explicit.")''')
    md('''## 8. Annotate manually in the desktop tool
    Groups: Points, Lines, Arcs, Optional Context. Leave unnecessary features unannotated.
    `out_of_frame` is not `not_applicable`. Use the backed-up side swap only after checking
    a mistaken whole-venue convention; then review affected features and orientation again.''')
    code('''print("VS Code PowerShell terminal at the project root:")
    print(".venv/Scripts/python.exe -B tools/annotate_court_geometry.py --manifest data/court_registration_v2/manifests/phase2_pilot_img3110.json")
    print("Guide: outputs/court_registration_v2/half_court/PILOT_REVIEW.html")
    print("No suggestion or correction is automatically verified.")''')
    md('''## 9. Preserve physical-court groups
    All views of one court stay in one future partition. A new angle is not an unseen court.
    Existing datasets/splits are unchanged; this worklist is an annotation queue.''')
    code('''print("Physical court group:", entry["court_id"])
    print("Recording:", entry["recording_id"], "| frame:", entry["frame_index"])
    print("Training and evaluation: not started")''')
    md('''## 10. Stop for human review
    Confirm or revise the pilot orientation. Review all six draft features, especially the
    boundary/three-point markings, then annotate other visible paint corners and lines.
    Do not force extra points to reach a target count. Keep dimensions unknown until verified.
    See `docs/court_registration_v2/ANNOTATION_SCHEMA.md` and the half-court pilot guide.
    No model training or automatic calibration follows this step.''')
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (CourtVision .venv)',language='python',name='python3'),language_info=dict(name='python',version='3')))
    for i,c in enumerate(nb.cells):c['id']=f'court-registration-v2-{i:02d}'
    destination=ROOT/'notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb'
    text=nbf.writes(nb)+'\n'
    if destination.exists() and destination.read_text(encoding='utf-8')!=text and '--update-generated' not in sys.argv:
        raise ValueError('Refusing to overwrite an edited notebook. --update-generated rebuilds this calibration notebook only.')
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(text,encoding='utf-8')
    print(destination)

if __name__=='__main__':main()
