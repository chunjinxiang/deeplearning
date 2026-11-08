"""Construct the new student-facing notebook; refuses to replace a different file."""
from pathlib import Path
import sys
import inspect
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[2]

def main():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(inspect.cleandoc(s)))
    def code(s):cells.append(nbf.v4.new_code_cell(inspect.cleandoc(s)))
    md('''# CourtVision v2 — ground-truth court registration

    **Phase 1: human annotations and geometry only.** We will eventually detect several named
    floor landmarks and court lines on new courts. Here we first make their identities,
    dimensions, provenance and calibration checks explicit. There is no automatic model inference.

    A homography maps one flat plane into an image. Four non-collinear correspondences are the
    mathematical minimum; additional distributed points permit RANSAC consistency checks.
    A hoop is above the floor, so it can help interpret orientation but cannot be a floor-plane
    correspondence. A small fit residual is not independent accuracy.

    The real images available here have reviewed pixel labels but **unverified venue dimensions**.
    The notebook therefore demonstrates their pixel geometry in a dimensionless projective frame.
    Metric court registration stays blocked until a human verifies the v2 labels, orientation,
    marking convention and the actual court's dimensions.''')
    md('''## 1. Imports and reproducible paths
    Select the project's `.venv` Python kernel. Paths are anchored to the repository, whether
    this notebook runs from its directory or the project root. No old module is modified.''')
    code('''from pathlib import Path
    import sys
    candidates = [Path.cwd(), *Path.cwd().parents]
    ROOT = next((p for p in candidates if (p / "courtvision/court_registration_v2/core.py").is_file()), None)
    if ROOT is None:
        raise RuntimeError("Open this notebook inside the CourtVision project.")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    from IPython.display import display
    from courtvision.court_registration_v2.core import (
        DATA, read_json, read_image, empty_annotation, template, calibrate,
        overlay, point_line_residuals, save_png, write_json, digest, validate)
    from courtvision.court_registration_v2.examples import legacy_pixel_example
    from courtvision.court_registration_v2.suggestions import edge_segments
    OUTPUT = ROOT / "outputs/court_registration_v2/notebook"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("Project:", ROOT)
    print("OpenCV:", cv2.__version__, "— no trained model loaded")''')
    md('''## 2. Select one source image
    This eight-image worklist contains references to original files, not copied training data.
    Start with image 0. All its old A/B/C/D labels are reviewed and visible. Other images may
    have partial labels: the diagnostic will report that limitation rather than invent corners.''')
    code('''WORKLIST = DATA / "manifests/phase1_worklist.json"
    IMAGE_INDEX = 0
    V2_ANNOTATION_PATH = None  # Optional explicit path; otherwise use this image's saved v2 label.
    CUSTOM_TEMPLATE_PATH = None  # For an explicitly measured custom court only.
    entries = read_json(WORKLIST)["images"]
    entry = entries[IMAGE_INDEX]
    image = read_image(entry["path"])
    assert digest(entry["path"]) == entry["sha256"]
    assert image.shape[:2] == (entry["height"], entry["width"])
    print(entry["path"])
    print("Court:", entry["court_id"], "| recording:", entry["recording_id"])
    print("Frame:", entry["frame_index"], "| original resolution:", image.shape[1], "x", image.shape[0])
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); ax.axis("off"); plt.show()''')
    md('''## 3. Physical identities and image labels
    `end_0/end_1` identify fixed physical basket ends; `side_0/side_1` identify fixed sidelines.
    They never mean image left/right. Annotate each end's paint corners, boundary intersections
    and applicable three-point junctions by name. A manual orientation decision must persist
    across recordings of the same court.

    Visible confirmed planar points may enter homography. Occluded, out-of-frame, uncertain
    and unannotated features do not. Annotated line/arc samples are checked separately, not
    paired arbitrarily with template samples. Rim/backboard features remain non-planar context.''')
    code('''label_path = ROOT / V2_ANNOTATION_PATH if V2_ANNOTATION_PATH else DATA / "annotations" / (entry["image_id"] + ".json")
    annotation = read_json(label_path) if label_path.exists() else empty_annotation(entry)
    validate(annotation, check_image=True)
    if annotation["image"]["sha256"] != entry["sha256"] or annotation["image"]["path"] != entry["path"]:
        raise ValueError("Selected annotation belongs to another image.")
    print("V2 label:", label_path, "|", annotation["review_status"])
    print("Orientation:", annotation["orientation"])
    print("Venue dimension review:", annotation["court"]["dimensions_status"])
    print("Confirmed features:", sum(f["confirmed"] for f in annotation["features"].values()))''')
    md('''## 4. Load verified definitions, without assigning them to an unknown court
    The catalogue pins FIBA 2024 and NBA 2025–26 rule-book definitions. Metres are used internally.
    An official definition does **not** establish that an outdoor or recreational court follows it.
    Custom dimensions must be explicitly supplied from evidence; unknown means no metric template.

    Sources: [FIBA Article 2](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf),
    [NBA court diagram, page 8](https://cdn.nba.com/manage/2026/01/Official-2025-26-NBA-Playing-Rules.pdf).
    The schema documents each line's edge convention so annotation and geometry agree.''')
    code('''catalog = {name: read_json(DATA / "templates" / (name + ".json"))
               for name in ["FIBA_2024", "NBA_2025_26", "unknown"]}
    for name, definition in catalog.items():
        dimensions = definition["dimensions_m"]
        print(name, None if dimensions is None else (dimensions["length"], dimensions["width"]), "metres")
    declared = annotation["court"]["standard"]
    if declared == "custom":
        if CUSTOM_TEMPLATE_PATH is None:
            raise ValueError("Set CUSTOM_TEMPLATE_PATH to this court's measured template; no defaults are assumed.")
        selected_template = read_json(CUSTOM_TEMPLATE_PATH)
    else:
        selected_template = catalog[declared]
    print("Selected for this venue:", selected_template["template_id"])''')
    md('''## 5. Attempt checked metric calibration
    OpenCV fits **court → image** with RANSAC, making its threshold native image pixels;
    the inverse provides image → court. The code rejects absent review evidence, non-planar
    features, insufficient/duplicate/degenerate correspondences, weak consensus and unstable fits.
    The default image should print **setup required**, not silently use FIBA dimensions.''')
    code('''metric_result = None
    try:
        metric_result = calibrate(annotation, selected_template, threshold_px=4.0)
        print("Named inliers:", metric_result["inlier_count"], "/", metric_result["total_points"])
        print("Fit quality:", metric_result["quality"])
    except ValueError as error:
        print("Metric calibration unavailable:", error)''')
    md('''## 6. Working local example using existing reviewed pixel ground truth
    When metric setup is incomplete, we can still demonstrate the original four paint labels
    as a **dimensionless projective quadrilateral**. The unit square is only a coordinate gauge:
    it does not assert a square paint area, known dimensions, physical distances or a v2 orientation.
    This operation does not import or verify annotations. No full-court metric lines are invented.''')
    code('''result = metric_result
    projected = None
    if metric_result is not None:
        projected = overlay(image, selected_template, metric_result)
        print("Using reviewed v2 metric registration with recorded venue evidence.")
    else:
        try:
            _, projected, result = legacy_pixel_example(entry["source_label"], entry["path"])
            print("NON-METRIC diagnostic only:", result["units"])
        except ValueError as error:
            print("No valid four-visible-corner diagnostic for this image:", error)
    if projected is not None:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(cv2.cvtColor(projected, cv2.COLOR_BGR2RGB)); ax.axis("off")
        ax.set_title("Projected court lines" if metric_result else "Reviewed paint perimeter — dimensionless diagnostic")
        plt.show()
        save_png(OUTPUT / (entry["image_id"] + "_projection.png"), projected)
        write_json(OUTPUT / (entry["image_id"] + "_quality.json"), result)''')
    md('''## 7. Interpret calibration quality honestly
    A homography can fit exactly four points almost perfectly even when their identities or
    court dimensions are wrong. More spatially distributed named points permit outlier rejection;
    independent line annotations and held-out points provide stronger checks. Neither condition
    alone proves metric accuracy, and distant extrapolation remains uncertain.''')
    code('''if result is not None:
        for key in ["inlier_count", "total_points", "mean_inlier_error_px", "max_inlier_error_px",
                    "image_hull_fraction", "normalized_design_condition", "quality", "warning"]:
            print(key, ":", result[key])
    if metric_result is not None:
        line_checks = point_line_residuals(annotation, selected_template, metric_result)
        print("Separate line/curve checks:", line_checks or "No confirmed line annotations yet.")
    else:
        print("Metric accuracy, automatic identity and new-court generalization are NOT evaluated.")''')
    md('''## 8. Semi-automatic suggestions remain drafts
    Existing reviewed pixels can reduce clicking, but their v2 identities and marking convention
    need human review. Canny/Hough proposes edges without semantic names. Filled-paint masks and
    explicit-line masks are kept separate. Optical flow can propose nearby-frame positions, but
    consistent motion is not proof of a correct court identity. No model download or inference occurs.''')
    code('''proposals = edge_segments(image, limit=12)
    print(len(proposals), "unassigned edge proposals; none confirmed")
    print("Launch the desktop annotator from a terminal:")
    print(str(ROOT / ".venv/Scripts/python.exe"), str(ROOT / "tools/annotate_court_geometry.py"))''')
    md('''## 9. Court-grouped dataset preparation
    Every source file remains where it was. The worklist preserves original recording, court-family,
    frame, image hash and licensing metadata. Different camera filenames do not define independent courts.
    All eight images were previously inspected, so there is currently **no genuinely untouched test court**.
    The proposal is not frozen and is not a training-ready release.''')
    code('''proposal = read_json(DATA / "manifests/split_proposal.json")
    print(proposal["status"])
    for split in ["train", "validation", "test"]:
        print(split, "candidate images:", len(proposal[split + "_image_ids"]))
    print(proposal["test_status"])
    print("Original datasets, annotations and previous splits remain unchanged.")''')
    md('''## 10. Next single development step
    Complete a human-reviewed v2 pilot for one court: fix its physical orientation and dimensional
    evidence, then annotate at least six well-distributed visible planar landmarks and separate
    court-line segments where the image permits. If dimensions cannot be verified, keep the
    example non-metric. Use these annotations to validate the registration and review workflow
    before considering automatic detection or any model training.

    See `docs/court_registration_v2/ANNOTATION_SCHEMA.md` for exact semantic IDs, edge conventions,
    GUI instructions, review states, safeguards and the future split policy.''')
    nb=nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (CourtVision .venv)',language='python',name='python3'),language_info=dict(name='python',version='3')))
    # Fixed cell IDs make rebuilding deterministic.
    for i,c in enumerate(nb.cells):c['id']=f'court-registration-v2-{i:02d}'
    destination=ROOT/'notebooks/court_registration_v2/01_ground_truth_calibration.ipynb'
    destination.parent.mkdir(parents=True,exist_ok=True)
    text=nbf.writes(nb)+'\n'
    if destination.exists() and destination.read_text(encoding='utf-8')!=text and '--update-generated' not in sys.argv:
        raise ValueError('Refusing to overwrite an edited notebook. --update-generated explicitly rebuilds this new v2 notebook only.')
    destination.write_text(text,encoding='utf-8')
    print(destination)

if __name__=='__main__':main()
