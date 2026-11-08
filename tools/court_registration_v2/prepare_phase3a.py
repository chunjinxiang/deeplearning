"""Prepare exactly four isolated Phase 3A drafts; refuse to replace existing work.

Run from the project root with .venv/Scripts/python.exe -B and this script.
Only two native-resolution frames are saved. Other-angle images are referenced.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import csv
import html
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from courtvision.video_paths import resolve_video_path
from courtvision.court_registration_v2.core import (
    ROOT, DATA, FEATURES, read_json, read_image, save_png, write_json, digest,
    empty_annotation, validate)
from courtvision.court_registration_v2.propagation import (
    TrackingConfig, source_vertices, track_vertices, propagated_draft)

BATCH = DATA/'batches/phase3a_20261108'
OUT = ROOT/'outputs/court_registration_v2/phase3a'
PILOT = DATA/'annotations/img_7e6dd54e9e1526bb877c.json'
PILOT_SHA = '0dc77ff99c38aa27ea23d0f8d60d315ae7d1cbde11d0c0d6a68788adb047cb9c'
TARGETS = (60, 150)
IDS = ['phase3a_img3110_f000060', 'phase3a_img3110_f000150',
       'phase3a_all_angle2_2_f037588', 'phase3a_random_f000666']


def relative(p):
    return Path(p).relative_to(ROOT).as_posix()


def create_json(p, value):
    if p.exists():
        raise FileExistsError('Preserving existing file; choose another batch instead: '+str(p))
    write_json(p, value)


def csv_write(p, rows):
    with p.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tracking_visual(source, target, tracking, frame, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = tracking['records']
    fig, axes = plt.subplots(2, 1, figsize=(18, 11))
    for ax, im in zip(axes, [source, target]):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_xlim(-15, im.shape[1]+15)
        ax.set_ylim(im.shape[0]+10, 1160)
        ax.set_xlabel('Native image x (pixels)')
        ax.set_ylabel('Native image y (pixels)')
    axes[0].set_title('Reviewed frame 0: yellow vertices; red x = source vertices rejected for this target')
    accepted = [r for r in records if r['accepted']]
    rejected = [r for r in records if not r['accepted']]
    axes[1].set_title(f'Frame {frame}: {len(accepted)}/{len(records)} accepted vertex proposals; '
                      'red x = REJECTED estimates, never draft labels')
    for key in dict.fromkeys(r['feature_id'] for r in records):
        group = [r for r in records if r['feature_id']==key]
        source_points = np.asarray([r['source_xy'] for r in group])
        axes[0].plot(source_points[:,0], source_points[:,1], '.-', color='#ffd52e', lw=.8, ms=3)
        # Draw only adjacent accepted vertices. NEVER bridge a rejected vertex.
        for a,b in zip(group[:-1],group[1:]):
            if a['accepted'] and b['accepted']:
                pair=np.asarray([a['candidate_xy'],b['candidate_xy']])
                axes[1].plot(pair[:,0],pair[:,1],color='#24d9ba',lw=.8)
    if accepted:
        points=np.asarray([r['candidate_xy'] for r in accepted])
        plot=axes[1].scatter(points[:,0],points[:,1],c=[r['quality_score'] for r in accepted],
                            cmap='viridis',vmin=0,vmax=1,s=15,edgecolors='white',linewidths=.2)
        fig.colorbar(plot,ax=axes[1],label='Heuristic consistency score (not probability)',shrink=.7)
    for r in rejected:
        x,y=r['source_xy'];axes[0].plot(x,y,'x',color='#ff4a61',ms=6)
        if r['candidate_xy'] is not None:
            x,y=r['candidate_xy']
            if 0<=x<target.shape[1] and 0<=y<target.shape[0]:
                axes[1].plot(x,y,'x',color='#ff4a61',ms=6)
    fig.suptitle('Tracking diagnostics only: accepted fragments shown here may be withheld from the GUI draft.\n'
                 'Use the feature table for complete proposals; rejected estimates have no annotation status.',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(destination,dpi=140);plt.close(fig)


def contact_sheet(entries, documents, destination):
    tiles=[]
    for e,doc in zip(entries,documents):
        im=read_image(e['path']);canvas=im.copy()
        for key,f in doc['features'].items():
            if not f['pixels']:continue
            p=np.round(f['pixels']).astype(np.int32)
            if len(p)>1:cv2.polylines(canvas,[p],False,(40,220,255),3,cv2.LINE_AA)
            for xy in p:cv2.circle(canvas,tuple(xy),7,(40,220,255),2,cv2.LINE_AA)
        thumbnail=cv2.resize(canvas,(768,432));tile=np.full((515,768,3),245,np.uint8)
        tile[83:]=thumbnail
        count=sum(bool(f['pixels']) for f in doc['features'].values())
        for y,text in [(26,e['recording_id']+' | frame '+str(e['frame_index'])),
                       (52,f'{count} uncertain feature proposals | no confirmed annotations'),
                       (74,'Independent manual draft' if not count else 'Only complete accepted features shown')]:
            cv2.putText(tile,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.57,(25,25,25),1,cv2.LINE_AA)
        tiles.append(tile)
    save_png(destination,np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))


def main():
    # Preflight every annotation destination before any new annotation is saved.
    if BATCH.exists():raise FileExistsError('Batch exists; never overwrite reviewed/resumable work: '+str(BATCH))
    for image_id in IDS:
        for folder in ('annotations','drafts','suggestions'):
            if (DATA/folder/f'{image_id}.json').exists():raise FileExistsError(image_id)
    if digest(PILOT)!=PILOT_SHA:raise ValueError('Reviewed pilot changed; revalidate before propagation.')
    pilot=read_json(PILOT);validate(pilot,check_image=True)
    assert pilot['review_status']=='reviewed' and pilot['orientation']['confirmed']
    # Existing v2 records, templates, source labels and referenced images are
    # fingerprinted; the pilot is excluded from the editable worklist entirely.
    protected={relative(p):digest(p) for p in DATA.rglob('*.json')}
    worklist=read_json(DATA/'manifests/phase1_worklist.json')['images']
    other=[next(e for e in worklist if e['recording_id']==rid)
           for rid in ['all(angle2) (2).MOV','random.MOV']]
    for e in [pilot['image']]+other:
        assert digest(e['path'])==e['sha256']
        protected[e['path']]=digest(e['path'])
        if e.get('source_label'):protected[e['source_label']]=digest(e['source_label'])
    video=resolve_video_path('IMG_3110.MOV')
    print('Checking recording identity...',flush=True)
    video_sha=digest(video)
    if video_sha!=pilot['image']['source']['video_sha256']:raise ValueError('Recording identity mismatch.')
    source=read_image(pilot['image']['path'])
    cap=cv2.VideoCapture(str(video));frames={}
    fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps<=0 or total<=max(TARGETS):raise ValueError('Invalid recording metadata.')
    try:
        for index in range(max(TARGETS)+1):
            ok,im=cap.read()
            if not ok:raise ValueError('Decode failed at frame '+str(index))
            if index==0 and not np.array_equal(im,source):raise ValueError('Frame zero differs from the reviewed source grid.')
            if index in TARGETS:frames[index]=im.copy()
    finally:cap.release()
    OUT.mkdir(parents=True,exist_ok=True);(BATCH/'images').mkdir(parents=True)
    entries=[];documents=[];results=[];manifest_rows=[]
    vertices=source_vertices(pilot);config=TrackingConfig()
    for number,index in enumerate(TARGETS):
        image_id=IDS[number];image_path=BATCH/'images'/f'IMG_3110_f{index:06d}.png'
        save_png(image_path,frames[index]);h,w=frames[index].shape[:2]
        source_info=deepcopy(pilot['image']['source'])
        source_info.update(frame_index=index,timestamp_seconds=index/fps,
                           sampling_method='phase3a_short_interval_manual_visual_selection',
                           fps=fps,total_frames=total,original_resolution=[w,h],rotation_applied_degrees=0)
        entry=dict(image_id=image_id,path=relative(image_path),sha256=digest(image_path),width=w,height=h,
            court_id=pilot['image']['court_id'],recording_id='IMG_3110.MOV',frame_index=index,
            timestamp_seconds=index/fps,source=source_info,camera_angle_id='img3110_pilot_view',
            camera_angle_description='Same pilot viewpoint with small observed camera movement; not assumed fixed.',
            court_identity_certainty='Same local physical court, grouped conservatively; dimensions unverified.',
            role='phase3a_annotation_pilot_only_not_training_split',rotation_requirement_degrees=0,
            selection_reason='Court markings visible; short same-recording interval; changed player position. '
                             'Intentionally similar court view for propagation evaluation, not independent data diversity.')
        print(f'Tracking 0 -> {index}: {len(vertices)} native-grid vertices...',flush=True)
        tracking=track_vertices(source,frames[index],vertices,source_recording='IMG_3110.MOV',
                                target_recording=entry['recording_id'],config=config)
        doc,summaries=propagated_draft(pilot,entry,tracking)
        doc['propagation']=dict(source_annotation=relative(PILOT),source_annotation_sha256=PILOT_SHA,
            source_image_sha256=pilot['image']['sha256'],source_frame=0,target_frame=index,
            diagnostic_path=relative(OUT/f'{image_id}_tracking.json'),feature_summary=summaries)
        validate(doc,check_image=True)
        tracking.update(source_annotation_sha256=PILOT_SHA,source_image_sha256=pilot['image']['sha256'],
            target_image_sha256=entry['sha256'],source_frame=0,target_frame=index,
            recording_id=entry['recording_id'],court_id=entry['court_id'],camera_angle_id=entry['camera_angle_id'],
            features=summaries)
        write_json(OUT/f'{image_id}_tracking.json',tracking)
        csv_rows=[]
        for r in tracking['records']:
            row=dict(feature_id=r['feature_id'],vertex_index=r['vertex_index'],source_x=r['source_xy'][0],
                source_y=r['source_xy'][1],candidate_x=r['candidate_xy'][0] if r['candidate_xy'] else None,
                candidate_y=r['candidate_xy'][1] if r['candidate_xy'] else None,accepted=r['accepted'],
                quality_score=r['quality_score'],fb_error_px=r['fb_error_px'],patch_ncc=r['patch_ncc'],
                eigenvalue=r['eigenvalue'],motion_px=r['motion_px'],consensus_error_px=r['consensus_error_px'],
                rejection_reasons='; '.join(r['reasons']))
            csv_rows.append(row)
        csv_write(OUT/f'{image_id}_vertices.csv',csv_rows)
        csv_write(OUT/f'{image_id}_features.csv',summaries)
        tracking_visual(source,frames[index],tracking,index,OUT/f'{image_id}_comparison.png')
        accepted=[r for r in tracking['records'] if r['accepted']]
        results.append(dict(image_id=image_id,frame_index=index,vertices_attempted=len(vertices),
            accepted_vertices=len(accepted),rejected_vertices=len(vertices)-len(accepted),
            complete_feature_proposals=sum(s['proposed_in_draft'] for s in summaries),
            withheld_features=[s['feature_id'] for s in summaries if not s['proposed_in_draft']],
            rejection_counts=dict(Counter(reason for r in tracking['records'] for reason in r['reasons'])),
            median_accepted_fb_px=float(np.median([r['fb_error_px'] for r in accepted])) if accepted else None,
            median_accepted_quality=float(np.median([r['quality_score'] for r in accepted])) if accepted else None,
            features=summaries))
        entries.append(entry);documents.append(doc)
        print(json.dumps({k:v for k,v in results[-1].items() if k!='features'}),flush=True)
    for i,old in enumerate(other,2):
        entry=deepcopy(old)
        entry.update(image_id=IDS[i],source_reference_image_id=old['image_id'],
            camera_angle_id=['all_angle2_2_view','random_view'][i-2],
            camera_angle_description='Separate recording/viewpoint; independently confirm venue-relative end and sides.',
            role='phase3a_independent_manual_annotation_only_not_training_split',
            rotation_requirement_degrees=0,
            selection_reason='Existing Phase 1 same-court angle reference; independent manual geometry, no copied pixels.')
        assert entry['court_id']==pilot['image']['court_id']
        doc=empty_annotation(entry)
        doc['notes']='Independent manual annotation. No optical flow across recordings; no legacy points copied. Confirm venue-relative orientation before labeling.'
        validate(doc,check_image=True);entries.append(entry);documents.append(doc)
    # Check immutability immediately before publishing any GUI draft.
    if any(digest(p)!=sha for p,sha in protected.items()):raise ValueError('Protected source changed during preparation.')
    for entry,doc in zip(entries,documents):
        create_json(DATA/'drafts'/f"{entry['image_id']}.json",dict(base_sha256=None,document=doc))
        manifest_rows.append(dict(image_id=entry['image_id'],image_path=entry['path'],recording_id=entry['recording_id'],
            frame_index=entry['frame_index'],timestamp_seconds=entry['timestamp_seconds'],
            camera_angle_id=entry['camera_angle_id'],court_id=entry['court_id'],
            rotation_requirement_degrees=0,draft_path=relative(DATA/'drafts'/f"{entry['image_id']}.json"),
            expected_save_path=relative(DATA/'annotations'/f"{entry['image_id']}.json"),
            review_status='draft',feature_proposals=sum(bool(f['pixels']) for f in doc['features'].values())))
    manifest=dict(schema_version=2,policy='Exactly four unreviewed Phase 3A images. Pilot excluded and immutable. '
        'All share one physical court; recording and camera angle kept separately. Not training or split membership.',
        immutable_reference=dict(annotation_path=relative(PILOT),sha256=PILOT_SHA),images=entries)
    create_json(BATCH/'manifest.json',manifest);csv_write(BATCH/'manifest.csv',manifest_rows)
    contact_sheet(entries,documents,OUT/'four_image_contact_sheet.png')
    audit=dict(status='prepared_for_manual_review_not_ground_truth',created_at=datetime.now().astimezone().isoformat(),
        manifest_path=relative(BATCH/'manifest.json'),images=manifest_rows,tracking_results=results,
        source_annotation_sha256=PILOT_SHA,protected_files=protected,
        protected_files_unchanged=all(digest(p)==sha for p,sha in protected.items()),
        video_sha256=video_sha,frame_zero_pixel_exact=True,training_started=False,
        limits=['Tracking scores are not calibrated probabilities or target-coordinate accuracy.',
                'RANSAC is an image-motion rejection check only; never calibration or coordinate imputation.',
                'Failed feature vertices cause the entire feature to be withheld from GUI geometry.',
                'No visibility negatives or human confirmations propagated.',
                'Two nearby frames intentionally share the source view and are not independent validation data.',
                'Physical court standard/dimensions remain unknown. All local views must stay in the same split group.'])
    create_json(OUT/'phase3a_summary.json',audit)
    report(audit)
    print('Prepared manifest:',relative(BATCH/'manifest.json'))
    print('Pilot unchanged:',digest(PILOT)==PILOT_SHA)


def report(audit):
    esc=html.escape
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>CourtVision Phase 3A annotation pilot</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1250px;margin:35px auto;padding:0 20px;color:#192532}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #cbd4dc;padding:7px;text-align:left}th{background:#edf3f6}img{max-width:100%;height:auto}code{overflow-wrap:anywhere}pre{white-space:pre-wrap;padding:14px;background:#edf3f6}li{margin:8px 0}</style>
<h1>Phase 3A: four images ready for manual review</h1><p>The reviewed pilot is unchanged and excluded from the GUI worklist. Two new IMG_3110 frames are saved at native 3840 x 2160 resolution. The other two images are existing 1920 x 1080 references, with independent empty drafts.</p>'''
    page+='<p>All four belong to <code>local_court_recordings_unverified</code>. Recording and camera-angle identities are separate manifest fields. The physical court standard and dimensions remain unknown.</p><img src="four_image_contact_sheet.png" alt="Four review images, only complete uncertain proposals plotted">'
    page+='<h2>Measured tracking results</h2><table><tr><th>Target frame</th><th>Accepted / attempted vertices</th><th>Rejected vertices</th><th>Complete features in draft</th><th>Median accepted FB error</th><th>Median heuristic score</th></tr>'
    for r in audit['tracking_results']:
        page+=f'<tr><td>{r["frame_index"]}</td><td>{r["accepted_vertices"]} / {r["vertices_attempted"]}</td><td>{r["rejected_vertices"]}</td><td>{r["complete_feature_proposals"]} / 15</td><td>{r["median_accepted_fb_px"]:.3f} px</td><td>{r["median_accepted_quality"]:.3f}</td></tr>'
    page+='</table><p>These are consistency measurements, not accuracy against target-frame ground truth. All proposals are <code>uncertain</code> and <code>confirmed: false</code>. A rejected estimate is retained only in diagnostics, never in draft pixels.</p>'
    page+='<h2>Acceptance rules</h2><p>Native-grid pyramidal Lucas-Kanade flow (31-pixel window, four pyramid levels), forward/backward error at most 1.5 px, minimum two-direction texture eigenvalue 0.0001, patch standard deviation at least 3, patch NCC at least 0.85, full patch inside both images, displacement at most 5% of the diagonal. A RANSAC image-motion consistency gate requires at least eight well-spread points, at least 60% consensus and at most 3 px residual. It rejects tracks; fitted coordinates never replace failed ones. Scores combine these consistency checks and are not visibility probabilities.</p>'
    for r in audit['tracking_results']:
        key=r['image_id'];page+=f'<h2>Frame {r["frame_index"]}</h2><p><a href="{key}_tracking.json">All vertex diagnostics</a> | <a href="{key}_vertices.csv">Vertex CSV</a> | <a href="{key}_features.csv">Feature CSV</a></p>'
        page+='<table><tr><th>Feature</th><th>Accepted vertices</th><th>GUI proposal</th></tr>'
        for s in r['features']:
            page+=f'<tr><td>{esc(s["feature_id"])}</td><td>{s["accepted_vertices"]}/{s["vertices"]}</td><td>{"Uncertain; review required" if s["proposed_in_draft"] else "Withheld; manually annotate"}</td></tr>'
        page+='</table><p>Rejection reason counts (one vertex can have several): '+esc(json.dumps(r['rejection_counts']))+'</p>'
        page+=f'<img src="{key}_comparison.png" alt="Reviewed source and target-frame flow diagnostic with confidence and rejected vertices">'
    page+='<h2>Open the existing annotation GUI</h2><p>From the project root in the VS Code terminal:</p><pre>.\\.venv\\Scripts\\python.exe tools/annotate_court_geometry.py --manifest data/court_registration_v2/batches/phase3a_20261108/manifest.json</pre>'
    page+='<ol><li>Review IMG_3110 frames 60 and 150 first. Disable Auto-next while correcting proposals, because these uncertain features already have geometry. Manually draw the withheld features using the source comparison; do not copy pixels unchanged.</li><li>Confirm physical end/side orientation against the pilot anchors; target orientation is deliberately unconfirmed. Use the far free-throw stripe edge and outer three-point stripe edge.</li><li>Annotate all(angle2) (2).MOV frame 37588 and random.MOV frame 666 independently. Both drafts contain zero coordinates. The half-court filter defaults to end_0 but does not establish physical orientation.</li><li>Check each feature and its visibility before confirming. Unannotated does not mean not visible. The two source absence claims and the opposite-end/optional features were not copied.</li><li>Enter the reviewer, select reviewed last and Save. No target becomes reviewed automatically. Use Next/Previous to move through the four-image manifest.</li></ol>'
    page+='<h2>Exact paths</h2><table><tr><th>Image</th><th>Current draft</th><th>Save destination after GUI Save</th></tr>'
    for row in audit['images']:
        page+='<tr>'+''.join('<td><code>'+esc(row[k])+'</code></td>' for k in ['image_path','draft_path','expected_save_path'])+'</tr>'
    page+='</table><h2>Limits and preservation</h2><ul>'+''.join('<li>'+esc(s)+'</li>' for s in audit['limits'])+'</ul>'
    page+=f'<p>Original pilot SHA256 before and after: <code>{PILOT_SHA}</code>. All {len(audit["protected_files"])} fingerprinted existing inputs are unchanged. No training, annotation verification, metric homography, commit or push occurred.</p><p><a href="phase3a_summary.json">Machine-readable preparation audit</a></p></html>'
    with (OUT/'report.html').open('x',encoding='utf-8') as stream:stream.write(page)


if __name__=='__main__':main()
