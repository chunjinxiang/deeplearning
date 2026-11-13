"""Read-only pilot audit; produces a guide, never modifies annotation records."""
from pathlib import Path
import sys
import html
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from courtvision.court_registration_v2.core import DATA,read_json,read_image,digest,write_json,validate
from courtvision.court_registration_v2.half_court import feature_groups,feature_help

OUT=ROOT/'outputs/court_registration_v2/half_court'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    entry=read_json(DATA/'manifests/phase2_pilot_img3110.json')['images'][0]
    saved=DATA/'annotations'/f"{entry['image_id']}.json"
    draft=DATA/'drafts'/f"{entry['image_id']}.json"
    source=saved if saved.exists() else draft
    payload=read_json(source);doc=payload if saved.exists() else payload['document'];validate(doc,check_image=True)
    before=digest(source);image=read_image(entry['path']);rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    legacy=read_json(entry['source_label']);old={p['id']:p['xy'] for p in legacy['landmarks']}
    mapping={'A':'end_0.paint_baseline.side_1','B':'end_0.paint_freethrow.side_1',
             'C':'end_0.paint_freethrow.side_0','D':'end_0.paint_baseline.side_0'}
    flagged={
        'end_0.paint_baseline.side_0':'Background paint/baseline corner (near legacy A). If you confirm the proposed axes, this belongs to side_1. Recheck the marking edge.',
        'end_0.paint_freethrow.side_0':'Background paint/free-throw corner (near legacy B). If you confirm the proposed axes, this belongs to side_1. Recheck the marking edge.',
        'end_0.lane.side_0':'Background lane boundary. If you confirm the proposed axes, this belongs to side_1.',
        'end_0.boundary_corner.side_0':'R1: background boundary candidate. Check that this is a BASKETBALL baseline/sideline intersection, not the other sport\'s rectangle. Identity is not established by this audit.',
        'end_0.threepoint_junction.side_0':'R2: background join candidate. Verify a straight THREE-POINT stripe actually changes to the outer arc here. Do not use an unrelated line intersection or free-throw semicircle.',
        'end_0.threepoint_straight.side_0':'R3: background segment candidate. Verify it is the basketball straight three-point marking; its saved endpoints do not establish that identity.',
    }
    rows=[]
    for key,f in doc['features'].items():
        if f['state']=='unannotated':continue
        rows.append(dict(current_id=key,state=f['state'],confirmed=f['confirmed'],pixels=f['pixels'],
                         review=flagged.get(key,'Inspect physical feature identity and marking edge; no automatic change.')))
    fig,(ax,detail)=plt.subplots(2,1,figsize=(18,14),gridspec_kw={'height_ratios':[2,1]})
    ax.imshow(rgb);ax.axis('off')
    ax.set_title('IMG_3110.MOV — frame 0 — 3840 x 2160\nPROPOSED physical orientation: HUMAN CONFIRMATION REQUIRED',fontsize=15)
    style=dict(facecolor='#ffffff',alpha=.88,edgecolor='none',pad=5)
    ax.annotate('end_0: dark-blue padded basket',xy=(530,1000),xytext=(80,300),fontsize=12,bbox=style,arrowprops={'arrowstyle':'->','color':'cyan','lw':2})
    ax.text(1450,1120,'side_1: wall / greenery side',fontsize=12,bbox=style)
    ax.text(1300,2000,'side_0: physical foreground side in THIS pilot frame',fontsize=12,bbox=style)
    detail.imshow(rgb);detail.set_xlim(0,3000);detail.set_ylim(1720,1160);detail.axis('off')
    detail.set_title('Paint feature guide from existing pixel references; inspect edge convention yourself. No new labels saved.',fontsize=11)
    offsets={'A':(300,1200),'B':(1850,1200),'C':(1850,1680),'D':(50,1680)}
    for legacy_id,key in mapping.items():
        xy=old[legacy_id]
        detail.plot(*xy,'o',mec='black',mfc='cyan',ms=7)
        detail.annotate(key+'\n(legacy '+legacy_id+' location)',xy=xy,xytext=offsets[legacy_id],fontsize=10,
                        bbox=style,arrowprops={'arrowstyle':'->','color':'cyan','lw':1.7})
    for number,key in enumerate(['end_0.boundary_corner.side_0','end_0.threepoint_junction.side_0','end_0.threepoint_straight.side_0'],1):
        f=doc['features'][key]
        if not f['pixels']:continue
        xs,ys=zip(*f['pixels']);detail.plot(xs,ys,'x--',color='#ff7733',ms=8,lw=2)
        detail.annotate('R'+str(number)+' ?',f['pixels'][0],xytext=(0,-23 if number==3 else 12),textcoords='offset points',fontsize=10,
                        bbox=style,color='#a83c00')
    fig.text(.5,.012,'Guide only. Confirm permanent venue anchors before correcting sides. Unknown standard, physical layout and dimensions remain unknown.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.03,1,1));fig.savefig(OUT/'half_court_labeling_guide.png',dpi=150);plt.close(fig)
    checklist={g:[dict(id=k,description=feature_help(k)) for k in keys] for g,keys in feature_groups().items()}
    report=dict(image=entry,annotation_source=str(source.relative_to(ROOT)),annotation_sha256=before,
                saved_final_annotation=saved.exists(),review_status=doc['review_status'],annotated_features=len(rows),
                confirmed_features=sum(f['confirmed'] for f in doc['features'].values()),
                proposed_orientation=dict(end_0='dark-blue padded basket',side_0='physical foreground side of this pilot',side_1='wall/greenery side',confirmed=False),
                manual_review=rows,proposed_legacy_location_guide=mapping,checklist=checklist,
                annotations_modified=False,metric_dimensions_verified=False,
                supersedes='Phase 2 pilot guide proposed the reverse side convention; retain it only as historical evidence.')
    write_json(OUT/'pilot_review.json',report)
    table=''.join('<tr><td><code>'+html.escape(r['current_id'])+'</code></td><td>'+html.escape(str(r['pixels']))+'</td><td>'+html.escape(r['review'])+'</td></tr>' for r in rows)
    checks=''.join('<h3>'+g+'</h3><ul>'+''.join('<li><code>'+item['id']+'</code> — '+html.escape(item['description'])+'</li>' for item in items)+'</ul>' for g,items in checklist.items())
    content=rf'''<!doctype html><meta charset="utf-8"><title>CourtVision half-court pilot review</title>
    <style>body{{font:16px/1.5 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#182b3c}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd6dc;padding:10px;text-align:left}}code{{overflow-wrap:anywhere}}.notice{{background:#fff3cf;padding:16px}}pre{{background:#eef3f5;padding:16px;white-space:pre-wrap}}</style>
    <h1>Single Basket / Half-Court — manual pilot review</h1>
    <p class="notice"><b>No source image or annotation was changed.</b> There are {len(rows)} annotated features, all still subject to review.
    The current source is <code>{report['annotation_source']}</code>. Review status: {doc['review_status']}.
    This guide supersedes the earlier Phase 2 side convention; it is a proposal, not verified ground truth.</p>
    <p>Source: <code>{entry['path']}</code>; IMG_3110.MOV, frame 0, 3840 × 2160.
    Court group: <code>{entry['court_id']}</code>. Same local physical court per existing provenance; venue name/address,
    physical half/full layout, court standard and dimensions are not established by this frame.</p>
    <img src="half_court_labeling_guide.png" alt="Real pilot frame with proposed orientation, paint names and flagged draft features">
    <h2>Confirm the physical orientation first</h2>
    <p>Proposed: <b>end_0 = dark-blue padded basket; side_0 = foreground physical side in this pilot;
    side_1 = wall/greenery physical side.</b> Record permanent physical anchors. These sides must stay the same
    when the camera moves. Camera-near is not a permanent definition. The opposite basket may be outside the frame;
    leave layout unknown unless you independently know whether the venue is physically one basket or a full court.</p>
    <h2>Exactly what to review</h2><table><tr><th>Current draft ID</th><th>Original pixels</th><th>Review action</th></tr>{table}</table>
    <p>After confirming the proposal, the background paint/baseline, paint/free-throw and lane records belong to
    <code>side_1</code>. The foreground paint locations are legacy D (baseline) and C (free-throw), now proposed
    <code>end_0.paint_baseline.side_0</code> and <code>end_0.paint_freethrow.side_0</code>.
    The three R-marked records require feature-identity review as well as side review. A side swap alone does not validate them.
    If uncertain, choose <code>uncertain</code> or clear them to <code>unannotated</code>; do not confirm them merely to gain points.</p>
    <h2>Launch and review</h2><pre>.venv\Scripts\python.exe -B tools\annotate_court_geometry.py --manifest data/court_registration_v2/manifests/phase2_pilot_img3110.json</pre>
    <ol><li>Run the command from a VS Code PowerShell terminal at the project root. The GUI resumes the preserved draft.</li>
    <li>Keep Single Basket / Half-Court and select end_0. Read the orientation instructions. Keep physical layout unknown unless independently established.</li>
    <li>If you agree with the proposal, enter permanent end_0 and side_0 anchors. Select visible end_0. Use “Swap side IDs (preview + backup)” only if the old convention is reversed throughout this annotation.
    The preview lists every affected record. It swaps complete records simultaneously, retaining both sides, and creates backups under <code>data/court_registration_v2/history/side_correction_*/</code>.
    It leaves orientation unconfirmed and affected features unconfirmed.</li>
    <li>Inspect all six records in the table. Correct individual clicks manually. Annotate the two foreground paint corners and foreground lane if identifiable;
    trace the visible yellow basketball baseline, free-throw stripe and outer three-point arc. Do not label white/red markings by assumption.</li>
    <li>Points: one click; lines: two clicks; arcs: multiple clicks then Enter. Wheel zoom, right-drag pan, Undo, Fit, Delete feature. Original-resolution pixels are preserved.</li>
    <li>Use out_of_frame for known features outside the image, not_visible for unknown visibility reason, uncertain for doubtful identity/location,
    and not_applicable only for known physical nonexistence with an explicit reason. Unnecessary features may stay unannotated.</li>
    <li>Explicitly confirm each inspected feature, confirm orientation only after checking it, enter your reviewer name, select reviewed, and Save.
    Keep court standard unknown and dimensions unverified without evidence. No homography should be computed for the current pilot.</li></ol>
    <p>New saved annotation: <code>data/court_registration_v2/annotations/{entry['image_id']}.json</code>.
    Preview: <code>data/court_registration_v2/previews/{entry['image_id']}.png</code>.
    Initial byte-exact draft backup: <code>outputs/court_registration_v2/half_court/annotation_backups/drafts/{entry['image_id']}.json</code>.</p>
    <h2>Exact feature checklist (19 displayed, 40 retained in schema)</h2>{checks}
    <p>Boundary corners, sidelines and straight/arc joins are optional when their basketball identity is unclear.
    Hoop/backboard are above the floor and never enter homography. Do not invent hidden landmarks.</p>
    <h2>Remaining limits</h2><p>This change simplifies manual v2 preparation; it does not solve automatic landmark identity or determine dimensions.
    The half-court template crops a standard reference for display, not the surveyed boundary of a one-basket venue.
    Custom metric registration still needs every parameter supported by the existing rectangular-template schema; incomplete measurements remain blocked.
    Four confirmed points give no redundant accuracy check. Other sports markings, stripe-edge ambiguity, distortion and extrapolation remain concerns.</p>'''
    verification=OUT/'verification.json'
    if verification.exists():
        checks=read_json(verification)
        content+=f'<h2>Implementation checks</h2><p>{checks["tests_passed"]} tests passed, covering old-schema loading, both basket ends, save/load, original coordinates under zoom/pan, hidden-feature preservation, safe backed-up side swaps, concurrent edit protection, and calibration rejection. The notebook executed from both the project root and its own directory, with zero cell errors and calibration correctly blocked. {checks["protected_file_count"]} protected files retained their hashes.</p>'
        content+='<p>Real Tk controls were exercised on a temporary copy of the pilot draft. No live pilot label was saved, relabeled or verified. No training, commit or push was performed.</p>'
    files=['courtvision/court_registration_v2/core.py','courtvision/court_registration_v2/gui.py','courtvision/court_registration_v2/half_court.py',
           'docs/court_registration_v2/ANNOTATION_SCHEMA.md','notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb',
           'tools/court_registration_v2/build_notebook.py','tools/court_registration_v2/prepare_half_court_pilot.py',
           'tools/court_registration_v2/check_half_court.py','tests/court_registration_v2/test_half_court.py']
    content+='<h2>Changed or added implementation files</h2><ul>'+''.join('<li><code>'+p+'</code></li>' for p in files)+'</ul><p>Artifacts are separate under <code>outputs/court_registration_v2/half_court/</code>. Official template JSON files, saved pilot draft/image, historical labels/splits and integration notebook remain unchanged. Stop here for human review.</p>'
    (OUT/'PILOT_REVIEW.html').write_text(content,encoding='utf-8')
    assert digest(source)==before
    print('Guide:',OUT/'half_court_labeling_guide.png')
    print('Review:',OUT/'PILOT_REVIEW.html')

if __name__=='__main__':main()
