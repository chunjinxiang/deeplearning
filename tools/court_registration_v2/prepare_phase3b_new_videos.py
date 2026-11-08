"""Prepare eight independent v2 drafts from the reviewed Phase 3B previews.

No model, copied coordinates, inferred visibility, or test3 decoding. Existing
inputs are immutable; rerunning against an existing batch is rejected.
"""
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from copy import deepcopy
import html
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import (
    ROOT, DATA, FEATURES, read_json, digest, empty_annotation, validate,
    read_image, save_png, write_json,
)

OUT = ROOT/'outputs/court_registration_v2/phase3b_new_videos_20261109'
BATCH = DATA/'batches/phase3b_new_videos_20261109'
SELECTION = {'test1.mp4': (0,52,86,137), 'test2.mp4': (0,71,141,212)}
ROLES = {'test1.mp4':'training_candidate', 'test2.mp4':'validation_candidate', 'test3.mp4':'held_out_testing_candidate'}
GROUPS = {'test1.mp4':'provisional_pexels_5192155_court',
          'test2.mp4':'provisional_mixkit_44444_court',
          'test3.mp4':'provisional_pexels_18397369_court'}
NOTES = {
    ('test1.mp4',0): 'Wide aerial court context, both visible lane boundaries and surrounding grass; small paint features at native 4K.',
    ('test1.mp4',52): 'Closer aerial view, moving player near the free-throw area; more marking detail and changed scale.',
    ('test1.mp4',86): 'Basket approach and player jump; useful occlusion and larger markings, reduced foreground context.',
    ('test1.mp4',137): 'Partial paint view: free-throw/arc portions leave the image; baseline corners and lane fragments remain candidates. Never extrapolate.',
    ('test2.mp4',0): 'Wide oblique indoor view with paint, baseline, arc and overlapping sport lines.',
    ('test2.mp4',71): 'Camera has moved closer; player changes position, floor markings still broadly visible.',
    ('test2.mp4',141): 'Closer oblique paint view, player near the basket; foreground and arc coverage reduced.',
    ('test2.mp4',212): 'Hard partial view: much of the foreground/free-throw area is cropped; annotate only observable markings.',
}


def relative(p): return Path(p).relative_to(ROOT).as_posix()


def create_json(p, value):
    if p.exists(): raise FileExistsError('Preserving existing work: '+str(p))
    write_json(p, value)


def provenance(meta):
    """Preserve source evidence without claiming the CDN download grants ML rights."""
    name=meta['recording_id']; mix=name=='test2.mp4'
    page={'test1.mp4':'https://www.pexels.com/video/a-man-playing-basketball-in-a-court-5192155/',
          'test2.mp4':'https://mixkit.co/free-stock-video/talented-basketball-player-practicing-shots-44444/',
          'test3.mp4':None}[name]
    return dict(provider='Mixkit / Envato' if mix else 'Pexels',
        asset_id={'test1.mp4':'5192155','test2.mp4':'44444','test3.mp4':'18397369'}[name],
        source_url=meta['download_metadata']['hosturl'],
        referrer_url=meta['download_metadata']['referrerurl'],
        source_evidence='Local NTFS Zone.Identifier referrer/host metadata; trailing NUL removed',
        source_asset_page_url=page,source_asset_page_status='user supplied; official page text verified' if page else 'not resolved; user confirmed exact asset page unknown',
        creator='Pavel Danilyuk (public page attribution)' if name=='test1.mp4' else None,
        publication_date='2020-08-25 (page date; not verified capture date)' if name=='test1.mp4' else None,
        venue_name=None,capture_date=None,
        license_status='authorization_required_for_AI_development' if mix else 'ML_training_and_evaluation_clearance_unverified',
        item_specific_license=('Mixkit Stock Video Free License (verified asset-page declaration)' if mix else 'Pexels License (asset-page Free link)' if page else None),
        permission_evidence=None,user_confirmed_no_explicit_AI_permission=True,
        allowed_for_model_training=False,allowed_for_model_validation=False,allowed_for_model_testing=False,
        clearance_note=('Asset page declares Mixkit Stock Video Free License, but Mixkit terms also incorporate Envato Acceptable Use Policy; section 4(m) restricts unauthorized direct/indirect AI development. User confirms no explicit AI permission; model use remains blocked pending authorization or replacement.' if mix else
            'Pexels offers broad content rights but terms restrict unauthorized automated collection for ML. Its contributor/partner AI statements do not establish permission for this project. Manually supplied local files are not proven cleared or categorically prohibited by this audit; confirm intended ML training/evaluation use.'),
        checked_at_singapore=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).isoformat(),
        official_sources=(['https://mixkit.co/terms/','https://mixkit.co/license/',
          'https://help.elements.envato.com/hc/en-us/articles/31035788503321-Acceptable-Use-Policy'] if mix else
          ['https://www.pexels.com/terms-of-service/','https://www.pexels.com/legal-pages/license/',
           'https://help.pexels.com/hc/en-us/articles/27292485713945-AI-and-ML-FAQ']),
        user_source_urls_or_permission_received=bool(page),
        user_statement='User downloaded from respective platforms; exact physical venues unknown; no explicit AI training/evaluation permission obtained.')


def make_sheet(entries, destination, rows=2):
    cols=4 if len(entries)>4 else 2
    rows=(len(entries)+cols-1)//cols
    tw,th=640,475
    sheet=Image.new('RGB',(cols*tw,rows*th),'#13202c')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    for i,e in enumerate(entries):
        x=(i%cols)*tw;y=(i//cols)*th
        im=Image.fromarray(cv2.cvtColor(read_image(e['path']),cv2.COLOR_BGR2RGB))
        thumb=ImageOps.contain(im,(tw-16,355))
        sheet.paste(thumb,(x+8+(tw-16-thumb.width)//2,y+82))
        draw.text((x+12,y+8),f"{e['recording_id']} | frame {e['frame_index']} | {e['timestamp_seconds']:.3f} s",font=font,fill='white')
        draw.text((x+12,y+37),f"{e['width']} x {e['height']} | independent empty draft",font=small,fill='#cbdbe8')
        draw.text((x+12,y+59),'Venue unverified; usage clearance pending',font=small,fill='#ffda84')
        draw.text((x+12,y+441),'No copied labels | no automatic confirmation',font=small,fill='#cbdbe8')
    sheet.save(destination)


def prepare():
    if BATCH.exists(): raise FileExistsError('Batch already exists; refusing to overwrite images or annotation work.')
    metadata=read_json(OUT/'video_metadata.json')
    assert {m['recording_id'] for m in metadata}==set(ROLES)
    protected=read_json(OUT/'protected_before.json')
    # Also protect all legacy JSON, code and notebooks before writing this batch.
    for directory in ('data','courtvision','notebooks','docs','configs'):
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and p.suffix in ('.json','.py','.ipynb','.md','.csv','.yaml'):
                protected.setdefault(relative(p),digest(p))
    image_ids=[f'phase3b_{Path(name).stem}_f{i:06d}' for name,indices in SELECTION.items() for i in indices]
    for image_id in image_ids:
        for folder in ('annotations','drafts','suggestions'):
            if (DATA/folder/f'{image_id}.json').exists(): raise FileExistsError(image_id)
    # Read/hash only for held-out test3. It never enters the decoder below.
    for m in metadata:
        assert digest(m['path'])==m['sha256'], 'Source changed: '+m['path']
        protected[m['path']]=m['sha256']
    assert len({m['sha256'] for m in metadata})==3
    (BATCH/'images').mkdir(parents=True)
    entries=[]; native_checks=[]; records=[]
    for m in metadata:
        name=m['recording_id']; legal=provenance(m)
        record=dict(recording_id=name,source_path=m['path'],source_sha256=m['sha256'],metadata=m,
            court_group_id=GROUPS[name],physical_identity_confirmed=False,physical_venue_name=None,
            proposed_role=ROLES[name],split_frozen=False,ml_eligible=False,provenance=legal,
            historical_relation='New source proposal; does not modify previous Phase 3B audit candidates or V1/V2 splits',
            manual_identity_check_required=True,court_standard='unknown',dimensions_m=None,
            court_identity_evidence=('Visually distinct outdoor red surface, grass surroundings, simple basket pole; aerial view. No exact venue or absence from all prior external data proven.' if name=='test1.mp4' else
                'Visually distinct indoor brick/corrugated-metal gym, wooden floor and blue paint; different from Court A and earlier tan-wall gym. Exact venue/aliases still unknown.' if name=='test2.mp4' else
                'Not assessed visually in this task. Different provider asset ID/hash is not proof of a different physical court. User venue confirmation needed without development frame inspection.'),
            camera_movement=('Moving aerial approach changes scale/framing; not fixed' if name=='test1.mp4' else
                             'Moving closer/sideways toward basket; not fixed' if name=='test2.mp4' else 'NOT_ASSESSED: metadata-only held-out handling'),
            prior_preview_exposure=(dict(previewed=True,by='user during dataset selection',scope='unknown number of frames',
                implication='Held out from model development from this reservation onward; NOT a pristine never-seen test set') if name=='test3.mp4' else dict(previewed=True,by='development selection',scope='12 temporal thumbnails plus selected frames')))
        if name=='test3.mp4':
            record.update(test_reservation=dict(reserved=True,source_sha256=m['sha256'],
                frames_decoded_this_task=0,frames_extracted=0,annotations_created=0,include_in_gui=False,
                identity_confirmed=False,ml_usage_cleared=False,
                policy='No preview, sampling, inference, threshold tuning or development use. Review provenance/venue independently; resolve overlap before a final court-disjoint split.'))
            records.append(record);continue
        assert name in SELECTION and name!='test3.mp4'
        indices=SELECTION[name]; cap=cv2.VideoCapture(str(ROOT/m['path']))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
        assert cap.isOpened() and m['rotation_degrees']==0
        # Sequential decoding makes the zero-based frame index explicit.
        try:
            for index in range(max(indices)+1):
                ok,frame=cap.read()
                if not ok: raise ValueError(f'Decode failed: {name} frame {index}')
                if index not in indices:continue
                image_id=f'phase3b_{Path(name).stem}_f{index:06d}'
                p=BATCH/'images'/f'{Path(name).stem}_f{index:06d}.png'
                assert frame.shape[:2]==(m['height'],m['width'])
                save_png(p,frame)
                assert np.array_equal(read_image(p),frame), 'PNG changed native pixels'
                native_checks.append(dict(image_id=image_id,frame_index=index,lossless_native_roundtrip=True,
                    decoder_position_after_read=cap.get(cv2.CAP_PROP_POS_FRAMES),decoder_timestamp_seconds=cap.get(cv2.CAP_PROP_POS_MSEC)/1000))
                source=dict(kind='video_frame',path=m['path'],video=name,video_sha256=m['sha256'],
                    frame_index=index,timestamp_seconds=index/m['fps'],timestamp_basis='zero-based frame index / container FPS',
                    fps=m['fps'],total_frames=m['frame_count'],original_resolution=[m['width'],m['height']],
                    rotation_applied_degrees=0,native_to_annotation_pixel_transform=np.eye(3,dtype=int).tolist(),
                    source_url=legal['source_url'],source_asset_page_url=legal['source_asset_page_url'],
                    license_status=legal['license_status'],usage_clearance='not cleared for ML',
                    provenance_manifest=relative(BATCH/'split_proposal.json'),sampling_method='12 temporal previews, manual visual diversity selection')
                entry=dict(image_id=image_id,path=relative(p),sha256=digest(p),width=m['width'],height=m['height'],
                    court_id=GROUPS[name],court_identity_certainty='provisional source group; exact physical venue unverified',
                    recording_id=name,frame_index=index,timestamp_seconds=index/m['fps'],source=source,
                    camera_angle_id=f'{Path(name).stem}_moving_sequence_f{index:06d}',
                    camera_angle_description='Frame viewpoint within one moving-camera sequence, not an independent court',
                    role=ROLES[name],training_eligible=False,rotation_requirement_degrees=0,
                    selection_reason=NOTES[(name,index)],prior_model_use_in_CourtVision=False)
                doc=empty_annotation(entry)
                doc['notes']='Independent manual review draft. Zero copied/proposed points. Confirm venue-relative basket and side anchors before labeling. '
                doc['notes']+='Unknown court standard/dimensions; selected_end=end_0 is only a UI filter. Licensing and physical identity must be cleared before ML use. '
                doc['notes']+=NOTES[(name,index)]
                validate(doc,check_image=True)
                assert doc['review_status']=='draft' and not doc['orientation']['confirmed']
                assert all(f['state']=='unannotated' and not f['confirmed'] and not f['pixels'] for f in doc['features'].values())
                create_json(DATA/'drafts'/f'{image_id}.json',dict(base_sha256=None,document=doc))
                entries.append(entry)
        finally:cap.release()
        record['selected_frame_indices']=list(indices);record['frames_extracted']=len(indices)
        record['sequential_decode_last_frame']=max(indices);records.append(record)
    assert len(entries)==8 and all(e['recording_id']!='test3.mp4' for e in entries)
    assert len({e['sha256'] for e in entries})==8
    role_sets=defaultdict(set)
    for e in entries:role_sets[e['court_id']].add(e['role'])
    assert all(len(v)==1 for v in role_sets.values())
    manifest=dict(schema_version=2,policy='Eight independent unannotated development images only. No test3, no reviewed Court A work, no source labels copied. ML eligibility remains false.',
        images=entries,split_proposal=relative(BATCH/'split_proposal.json'))
    proposal=dict(status='PROVISIONAL_NOT_A_TRAINING_RELEASE',created_at_singapore=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).isoformat(),
        records=records,freeze_blockers=['Unverified physical venue identities / aliases','Unresolved AI training, validation and evaluation usage clearance','Eight unreviewed empty annotation drafts'],
        policy='One physical court per split. If any venue overlaps another split or old development source, merge its aliases and resolve split assignment before release. New asset IDs never establish venue independence.',
        existing_court_A_group='local_court_recordings_unverified',existing_court_A_reviewed_images_preserved=5,
        held_out_is_never_seen=False,no_test3_in_development_manifest=True,ml_ready_images=0)
    create_json(BATCH/'manifest.json',manifest);create_json(BATCH/'split_proposal.json',proposal)
    # Per-video manifests are useful for reviewing one provisional court at a time.
    for name in SELECTION:
        create_json(BATCH/f'manifest_{Path(name).stem}.json',dict(schema_version=2,policy=manifest['policy'],images=[e for e in entries if e['recording_id']==name]))
    make_sheet(entries,OUT/'development_contact_sheet.png')
    for name in SELECTION:make_sheet([e for e in entries if e['recording_id']==name],OUT/f'{Path(name).stem}_selected.png')
    rows=[dict(image_id=e['image_id'],image_path=e['path'],recording_id=e['recording_id'],
        frame_index=e['frame_index'],timestamp_seconds=e['timestamp_seconds'],court_id=e['court_id'],
        draft_path=relative(DATA/'drafts'/f"{e['image_id']}.json"),
        expected_annotation_path=relative(DATA/'annotations'/f"{e['image_id']}.json"),selection_reason=e['selection_reason']) for e in entries]
    create_json(OUT/'manual_labeling_queue.json',dict(images=rows))
    assert all(digest(p)==h for p,h in protected.items()), 'Protected input changed'
    verification=dict(status='PASS',schema_valid_drafts=8,features_per_draft=len(FEATURES),
        all_feature_states_unannotated=True,confirmed_features=0,coordinate_values_copied=0,
        native_pixel_roundtrips=native_checks,unique_saved_image_sha256=8,
        physical_groups_separate_only_provisionally=True,verified_physical_court_count_added=0,
        test3_decoded_or_extracted=False,test3_draft_or_gui_entry=False,
        test3_hash_before_after=digest(ROOT/'data/videos/test3.mp4'),
        protected_before=protected,protected_after={p:digest(p) for p in protected},
        protected_changed=[],existing_reviewed_annotations_preserved=5,ml_ready_images=0)
    create_json(OUT/'preparation_verification.json',verification)
    report(entries,records,verification)
    print(json.dumps(dict(batch=relative(BATCH),images=8,empty_drafts=8,test3_frames_decoded=0,
        protected_files_unchanged=len(protected),ml_ready_images=0),indent=2))


def report(entries,records,checks):
    esc=html.escape
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+esc(s)+'</th>' for s in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</table>'
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Phase 3B: new-video annotation preparation</title>
<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#1d2b38}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd6df;padding:10px;text-align:left;vertical-align:top}th{background:#eaf0f5}code,pre{font-size:13px;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f0f3f7;padding:12px}img{max-width:100%}.notice{background:#fff1d7;padding:14px}h2{margin-top:32px}a{color:#16589b}</style>
<h1>CourtVision v2 Phase 3B — development annotation batch</h1>
<p><strong>Prepared eight independent empty drafts: four from test1 and four from test2.</strong> All three videos were found in <code>data/videos/</code>, not a separate root <code>videos/</code> folder. Original files were neither moved nor renamed. The five reviewed Court A annotations and their images remain unchanged.</p>
<p class="notice">This is an annotation-review batch, not an approved ML dataset. Physical venue identities and usage rights are unresolved. There are <strong>0 cleared training/evaluation images</strong>. Test3 is reserved by source hash and excluded from all previews, extraction, drafts and model development in this task. Its earlier dataset-selection preview is recorded: it is not a pristine never-seen test set.</p>
<h2>Source metadata and movement</h2>'''
    text+=table(['Video / candidate role','Native metadata','Movement and identity'],[
        [r['recording_id']+' / '+r['proposed_role'],f"{r['metadata']['width']} × {r['metadata']['height']}<br>{r['metadata']['fps']:.6f} FPS<br>{r['metadata']['frame_count']} frames / {r['metadata']['duration_seconds']:.3f} s",esc(r['camera_movement'])+'<br>'+esc(r['court_identity_evidence'])] for r in records])
    text+='''<p>Duration is frame count/FPS from OpenCV metadata; source creation dates and metric dimensions are unknown. Test1/test2 show continuous camera movement in the 12 temporal preview samples. Optical-flow/RANSAC checks at 960×540 accepted all 11 adjacent sampled pairs per clip; median inlier displacement was 23.12 px per interval for test1 and 10.21 px for test2. These are image-motion diagnostics, not metric camera poses, calibration, or proof of no cuts between samples. Test3 movement was deliberately not assessed because that would require inspecting its frames.</p>
<p>Test1's red surface, grassy surrounds and pole basket differ from Court A and the previous residential candidates. Test2's brick/metal walls and blue paint differ from Court A and the earlier tan-wall video_test_5 gym. Perceptual-hash screening of frame 0 against 1,925 existing segmentation-archive records found nearest distances of 20/63 bits for each; visual review of five nearest candidates per clip found different structures. This limited screen does not certify a new venue or exclude all re-encodes, other angles or external source overlap. Test3 has no visual identity conclusion.</p>
<p><a href="camera_motion.json">Motion evidence</a> · <a href="existing_source_similarity_check.png">Existing-source comparison</a> · <a href="existing_source_similarity_check.json">Comparison member paths</a></p>
<h2>Exactly what to label next</h2><a href="development_contact_sheet.png"><img src="development_contact_sheet.png" alt="Eight development frames with native dimensions and frame indices"></a>'''
    text+=table(['Image ID / native file','Timestamp','Why included / review caution'],[
        [esc(e['image_id'])+'<br><code>'+esc(e['path'])+'</code>',f"{e['timestamp_seconds']:.3f} s",esc(e['selection_reason'])] for e in entries])
    text+='''<p>Frame indices are zero-based. Saved PNGs are original resolution with no resize, crop, rotation or annotation drawn into them; exact lossless decode/save/reload checks passed. Thumbnails alone are resized with preserved aspect ratio. The eight different frame hashes are not evidence of eight independent scenes: these are two short moving-camera sequences with correlated images. Late grass-only/hoop-only test1 frames were excluded. Visibility and partial geometry require manual decisions.</p>
<p>Test1's lane appears tapered/trapezoidal; do not force it onto a rectangular modern FIBA/NBA template. Test2 has intersecting colored sport markings; identify the basketball lane and stripe edges independently. Missing free-throw corners in later views must stay out_of_frame/uncertain when appropriate, never extrapolated. Physical dimensions and standards are left unknown throughout.</p>
<h2>Provisional grouping and test reservation</h2>'''
    text+=table(['Recording','Provisional group ID','Role / safeguards'],[[esc(r['recording_id']),'<code>'+esc(r['court_group_id'])+'</code>',esc(r['proposed_role'])+'; physical_identity_confirmed=false; ml_eligible=false'] for r in records])
    text+='''<p>These group IDs are provisional bookkeeping identifiers, not newly verified venues. Source hashes, asset IDs, camera frame/view and physical identity are recorded separately. This batch follows the requested test1/train, test2/validation, test3/test proposal; it does not relabel the previous residential/gym proposal or modify old splits. If future venue evidence connects any sources, merge all same-court aliases before freezing roles. Court A remains one group.</p>
<p>Test3 has 0 decoded frames, 0 extracted frames, 0 drafts and no GUI entry in this task. Its SHA-256 is reserved in the split proposal. The user already previewed it during selection, so report future results as <em>held out from model development after selection</em>, not fully untouched. Confirm its venue using independent provenance/user knowledge before test release. Public stock footage may also overlap pretrained-model corpora; this audit cannot exclude that.</p>
<h2>Source provenance and usage status</h2>'''
    text+=table(['Source','Recorded download URL','Usage status'],[
        [esc(r['recording_id'])+' / '+esc(r['provenance']['provider'])+' asset '+esc(r['provenance']['asset_id']),
         '<code>'+esc(r['provenance']['source_url'])+'</code><br>Evidence: local NTFS Zone.Identifier',
         esc(r['provenance']['license_status'])+'<br>'+esc(r['provenance']['item_specific_license'] or 'Item-specific license unresolved')+'<br>'+('<a href="'+esc(r['provenance']['source_asset_page_url'])+'">Verified asset page</a>' if r['provenance']['source_asset_page_url'] else 'Exact asset page unknown')+'<br>Venue unknown; user confirms no explicit AI permission.'] for r in records])
    text+='''<p>The Pexels license provides broad usage rights, while its terms restrict unauthorized automated collection for ML. Contributor/partner AI provisions do not establish this project's clearance. A CDN download alone is not proof of authorization for training or evaluation; the status remains unverified rather than a blanket prohibition. Sources: <a href="https://www.pexels.com/terms-of-service/">Pexels terms</a>, <a href="https://www.pexels.com/legal-pages/license/">license</a>, <a href="https://help.pexels.com/hc/en-us/articles/27292485713945-AI-and-ML-FAQ">AI/ML FAQ</a>.</p>
<p>Mixkit's terms incorporate Envato's Acceptable Use Policy. Section 4(m) restricts unauthorized direct or indirect AI development/enhancement. The user-supplied asset page explicitly declares the Mixkit Stock Video Free License, but that declaration does not remove the linked AI restriction. Keep test2 quarantined from model training/validation/evaluation until authorization is established or use an authorized replacement. Sources: <a href="https://mixkit.co/terms/">Mixkit terms</a>, <a href="https://mixkit.co/license/">license types</a>, <a href="https://help.elements.envato.com/hc/en-us/articles/31035788503321-Acceptable-Use-Policy">Envato policy</a>.</p>
<p>The user supplied test1/test2 asset pages and confirmed platform downloads, unknown venues and no explicit AI permission. Pexels test1's page credits Pavel Danilyuk and shows August 25, 2020; this is a publication/page date, not proof of filming location/date. Test3's exact page remains unknown. Local review drafts do not assert any rights grant. No source images were uploaded, CDN media downloaded, or model run.</p>
<h2>What can proceed and what is blocked</h2>
<p><strong>Can proceed:</strong> technical metadata checks, provenance documentation, provisional grouping, local selection/quality review and seeking permission or replacement recordings. The eight already-prepared images/drafts remain a quarantined manual-review worklist, not an approved training or evaluation dataset.</p>
<p><strong>Blocked for release/model use:</strong> training, validation-driven model decisions and test evaluation until intended-use permission is resolved. Mixkit has an explicit unauthorized-AI-use restriction; Pexels clearance remains unverified rather than categorically denied. Free-download status alone is not sufficient. Court-disjoint split freezing also remains blocked until physical identities/aliases are verified, especially test3. Prefer verified user-owned recordings or written authorization covering the intended ML use. Do not use visual difference as sole venue-independence evidence.</p>
<h2>Open the existing v2 GUI</h2><p>Run in the project-root VS Code PowerShell terminal:</p>
<pre>.\\.venv\\Scripts\\python.exe tools/annotate_court_geometry.py --manifest data/court_registration_v2/batches/phase3b_new_videos_20261109/manifest.json</pre>
<ol><li>Label test1 frames 0, 52, 86, 137, then test2 frames 0, 71, 141, 212. Per-video manifests are available if you prefer to review one source at a time.</li>
<li>Choose permanent venue anchors for end_0 and side_0 independently for each source. The default Single Basket / Half-Court view shows end_0; this is a filter, not an orientation confirmation. A one-basket image does not prove a physically half-court venue.</li>
<li>Use the existing exact paint, lane, baseline, free-throw, threepoint_junction/straight/arc and sideline feature names. Retain the tool's stripe-edge convention. Hoop/backboard are optional non-planar context.</li>
<li>All features start unannotated, with no coordinates or confirmations. Use visible only when identifiable; distinguish occluded, out_of_frame, not_visible and uncertain. Leave unnecessary features unannotated. Do not invent hidden pixels or court dimensions.</li>
<li>Auto-next is enabled by default. Place a point with one click, complete a segment with two clicks, or finish a polyline with Enter. Confirm only after manual checking; enter reviewer metadata and set reviewed when appropriate.</li>
<li>Save writes a new file under <code>data/court_registration_v2/annotations/phase3b_test1_f000000.json</code> (and the corresponding IDs for other images). Resume drafts live under <code>data/court_registration_v2/drafts/</code>. Existing Court A files are absent from this worklist.</li></ol>
<p>No automatic propagation was attempted even within these clips; every draft is independent. Optical flow here measures camera motion only. Court A pixels and visibility claims were never copied.</p>
<h2>Verification and deliverables</h2>'''
    text+=f"<p>Eight schema-valid drafts; {len(FEATURES)} unannotated features each; zero geometry and zero confirmations. All eight native PNG round trips passed. All {len(checks['protected_before'])} protected input hashes stayed unchanged, including the five reviewed annotation JSONs, their source images, and test3. No model training, integration/teammate changes, commit or push.</p>"
    text+='''<p>Machine-readable artifacts: <a href="../../../data/court_registration_v2/batches/phase3b_new_videos_20261109/manifest.json">GUI manifest</a>, <a href="../../../data/court_registration_v2/batches/phase3b_new_videos_20261109/split_proposal.json">provisional split/provenance/test reservation</a>, <a href="video_metadata.json">technical metadata</a>, <a href="manual_labeling_queue.json">exact image/draft/save paths</a>, <a href="preparation_verification.json">preservation and native-pixel checks</a>.</p>
<p><strong>Next step:</strong> manually inspect these eight drafts, confirm venue identity and source permissions, and keep test3 excluded from development. Phase 3B annotation preparation is complete; a verified multi-court training release is not.</p></html>'''
    # Report is this task's generated output; immutable annotations are never touched.
    (OUT/'report.html').write_text(text,encoding='utf-8')


if __name__=='__main__':prepare()
