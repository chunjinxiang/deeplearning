"""Write a concise local Phase 1 report from actual checks and inventory."""
from pathlib import Path
import html
import os
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,digest

OUT=ROOT/'outputs/court_registration_v2/phase1'
def esc(x):return html.escape(str(x))
def link(p,title=None):
    return f'<a href="{esc(os.path.relpath(ROOT/p,OUT).replace(chr(92),"/"))}">{esc(title or p)}</a>'
def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+x+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'

def main():
    checked=read_json(OUT/'verification.json');inventory=read_json(OUT/'repository_inventory.json')
    example=read_json(OUT/'local_reviewed_nonmetric.json');work=read_json(DATA/'manifests/phase1_worklist.json')
    proposal=read_json(DATA/'manifests/split_proposal.json')
    # Also verify the ignored historical release against its frozen content hashes.
    release=ROOT/'data/court_landmark_training/expanded75_20261108'
    frozen=read_json(release/'freeze.json')['hashes']
    assert all(digest(release/name)==expected for name,expected in frozen.items())
    created=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines()
    write_json(OUT/'created_files.json',dict(new_source_and_manifest_files=created,changed_original_files=[],frozen_release_files_verified=len(frozen)))
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><title>CourtVision registration v2 — Phase 1</title>
<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 22px;color:#213244}h1,h2{line-height:1.2}h2{margin-top:32px}.note{padding:16px;background:#edf4f8;border-left:5px solid #28708c}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:8px;border:1px solid #ccd6dc;vertical-align:top;overflow-wrap:anywhere;text-align:left}th{background:#edf2f5}.scroll{overflow:auto}img{max-width:100%}a{color:#15628b}code{overflow-wrap:anywhere}pre{background:#f0f2f4;padding:12px;overflow:auto}</style>
<h1>CourtVision automatic registration v2: Phase 1</h1>
<p>8 November 2026. Foundation and annotation workflow only. No model training, learned inference, source reorganization, integration changes, commits or pushes.</p>
<div class="note"><b>Implemented and checked.</b> The notebook, semantic schema, local desktop annotator, template catalogue, classical-CV suggestions and reference-only dataset queue are ready. Real metric registration still requires a human to verify venue dimensions, orientation and new semantic labels. Existing reviewed pixels are demonstrated in a dimensionless diagnostic, not promoted to new ground truth.</div>''']
    parts.append('<h2>Deliverables</h2><ul>')
    for p,title in [('notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb','Student notebook: 10 sections, nine executable cells'),
        ('docs/court_registration_v2/ANNOTATION_SCHEMA.md','Schema, edge convention, launch and annotation instructions'),
        ('tools/annotate_court_geometry.py','Desktop Tkinter annotation launcher'),
        ('courtvision/court_registration_v2/core.py','Explicit templates, annotation validation and checked homography'),
        ('courtvision/court_registration_v2/gui.py','Independent GUI and undo/draft/save workflow'),
        ('courtvision/court_registration_v2/suggestions.py','Unnamed edges, mask vertices and checked optical-flow proposals'),
        ('data/court_registration_v2/manifests/phase1_worklist.json','Eight-image reference worklist'),
        ('data/court_registration_v2/manifests/split_proposal.json','Unfrozen court-grouped split proposal'),
        ('tests/court_registration_v2/test_foundation.py','13 foundation tests')]:parts.append('<li>'+link(p,title)+'</li>')
    parts.append('</ul><p>All source additions are isolated in v2 directories except the requested launcher. Exact new paths are in <a href="created_files.json">created_files.json</a>. No original tracked file changed.</p>')
    parts.append('<h2>Repository and data findings</h2><p>The collection contains <b>13 video entries: eight loose files and five MOV members in season2.zip</b>. The ZIP was listed without extraction. Existing labels include 27 original local-workflow annotations, 14 new-recording annotations, and a historical 75-image frozen release. “Local workflow” includes external photos and must not be treated as a physical court ID.</p>')
    parts.append(table(['Video / archive','Member','Bytes'],[[esc(v['path']),esc(v.get('archive_member') or '—'),str(v['bytes'])] for v in inventory['video_entries']]))
    parts.append('<p>Existing segmentation audit records identify 1,294 broadcast images (761 with a paint annotation) and 631 mixed images (597 with the three-second-area class), plus two locally annotated CVAT line-mask images. These counts describe source assets, not verified v2 labels. The sources contain repeated recordings, upstream stretching/augmentation and ambiguous masks. Processed masks require source-pair traceability before reuse. Filled regions and explicit court lines are not interchangeable.</p>')
    parts.append('<p>Available cached court checkpoints include YOLO11n Pose and OpenHoopVision, with prior metadata/schema/safety reports under '+link('outputs/yolo11_court_feasibility_20261108/REPORT.html','the previous feasibility audit')+'. Its local ten-image evaluation produced no eligible named matches for either model under that protocol. No automatic semantic ground truth is imported from those predictions. Existing local segmentation/ResNet weights were listed but not loaded. Future adapters need an explicit schema and license/provenance review.</p>')
    parts.append('<h2>First annotation queue and split design</h2>')
    parts.append(table(['Image reference','Court family','Recording / origin','Prior split'],[[link(e['path'],Path(e['path']).name),esc(e['court_id']),esc(e['recording_id']),esc(e['prior_split'])] for e in work['images']]))
    parts.append('<p>Three views belong to the same recorded court. The five other references cover a green residential court family, blue/yellow court, grey asphalt court, grey 3x3 court and one indoor broadcast example. Exact external venue IDs remain unverified. No image was copied and no large frame extraction occurred.</p>')
    parts.append('<p>The proposal has <b>four training candidates, one validation candidate, three diagnostic/quarantine images, and zero test images</b>. These are roles for future review, not training-ready splits. All eight images were inspected in previous work. The test partition requires a genuinely new physical court reserved before development. All recordings/angles/augmentations from a court must remain together; unknown venue aliases must be resolved before freezing. Existing splits remain unchanged. There are currently <b>zero newly verified v2 annotation documents</b>.</p>')
    parts.append('<h2>Geometry and physical dimensions</h2><p>The new semantic vocabulary provides 18 planar named point IDs, line segments, polylines and explicitly non-planar hoop/backboard context. Original pixels and visibility states are preserved. Only confirmed, visible floor points enter RANSAC. Labels, orientation, dimensions and marking edges have separate gates. Template dimensions are version-pinned to '+
        '<a href="https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf">FIBA 2024 Article 2</a> and '+
        '<a href="https://cdn.nba.com/manage/2026/01/Official-2025-26-NBA-Playing-Rules.pdf">NBA 2025–26, page 8</a>. An official definition does not verify the actual court. Unknown geometry blocks metric calibration; custom rectangular geometry requires every measured parameter and evidence.</p>')
    parts.append('<p>The real example uses unchanged reviewed IMG_3110 frame-0 pixel labels. It projects only a dimensionless paint perimeter, with a mean fitting residual of '+f"{example['mean_inlier_error_px']:.8f}"+' px. This is a minimal four-point fit and <b>not an accuracy claim</b>. It does not establish v2 end/side identity, physical distances or a full-court metric map. Multi-landmark fitting is covered by a clearly synthetic 18-point test; no extra real-image ground truth was invented.</p><img src="local_reviewed_nonmetric.png" alt="Real reviewed paint perimeter, dimensionless diagnostic">')
    parts.append('<h2>Semi-automatic labeling findings</h2><p>Existing reviewed coordinates are available as draft proposals with their original source IDs. The reviewer must assign a v2 physical ID and explicitly confirm it. The image-edge demo returns 40 unnamed Hough segments; structural beams, players and unrelated lines are expected distractors. A paired original broadcast Paint mask produces four unassigned contour vertices. They remain uncertain and do not receive automatic landmark identities. Forward/backward optical flow passed a small synthetic translation test; real-video propagation remains unevaluated and is not applied to the dataset.</p><img src="mask_proposals_unverified.png" alt="Unverified mask contour proposals without semantic IDs">')
    parts.append('<h2>Checks completed</h2><ul><li>13 unit tests passed: dimensions/custom evidence, visibility masks, ID/coordinate rejection, undo/review reset, viewport coordinates, 18-point fitting, non-planar exclusion, outlier rejection, degeneracy, line residuals, mask separation and flow proposals.</li><li>All nine code cells executed without errors from both project root and notebook directory. The unverified real-court metric path correctly reports setup required.</li><li>Tk GUI event-handler smoke checks passed on an existing image: original coordinates after zoom/pan, undo/delete, segments/polylines, occluded state, save/reload, unsaved draft recovery, native preview dimensions and concurrent-writer rejection. All test labels lived in a temporary fixture directory.</li><li>Desktop screen capture was unavailable in this automation session. The Tk canvas image and saved overlay were inspected, but a full visual review of the desktop controls remains a manual launch check.</li><li>'+str(checked['original_files_checked'])+' original tracked files and '+str(len(frozen))+' frozen release files were hash-verified unchanged. Git has no tracked diff; only new files are untracked.</li></ul>')
    parts.append('<p>Evidence: <a href="verification.json">verification.json</a>, <a href="tests.txt">test log</a>, <a href="executed_project_root.ipynb">executed notebook (root)</a>, <a href="executed_notebook_directory.ipynb">executed notebook (notebook directory)</a>. No dependencies were installed and no model was downloaded, loaded or trained.</p>')
    parts.append(r'''<h2>Launch and next single step</h2><pre>.venv\Scripts\python.exe -B tools\annotate_court_geometry.py</pre>
<p>In the first image, choose a named point or line, draw it, select its visibility, and confirm the feature only after checking its physical identity. Leave unused features unannotated. Enter stable court orientation anchors and reviewer information; keep dimensions unverified without actual evidence. Save writes new editable JSON and a native-resolution preview under <code>data/court_registration_v2/annotations/</code> and <code>previews/</code>. The schema document provides full instructions.</p>
<p><b>Next single development step:</b> complete one human-reviewed v2 pilot court: establish stable physical orientation and dimensional evidence, then annotate at least six spatially distributed visible planar landmarks plus separate line segments in suitable views. If dimensions cannot be confirmed, retain non-metric status. Use that pilot to validate registration before any model training.</p>
<p>Remaining limits: automatic landmark identity is not solved; line/curve residuals are checks rather than a joint fitting objective; real-video flow propagation is untested; arbitrary nonrectangular/custom marking topology is unsupported; lens distortion and extrapolation require separate validation; no independent unseen test court is currently available.</p></html>''')
    (OUT/'REPORT.html').write_text('\n'.join(parts),encoding='utf-8')
    print('Saved',OUT/'REPORT.html')

if __name__=='__main__':main()
