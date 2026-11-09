"""Five-video technical preparation. Existing v2 files are immutable inputs."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import sys
from copy import deepcopy
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,digest,validate,read_image,save_png,empty_annotation
from courtvision.court_registration_v2.registration_assistance import register,propose,unassigned_edges
from courtvision.court_registration_v2.learning import collect,readiness,targets,image_metrics
from courtvision.court_registration_v2.workflow_policy import exclusion_reason,require_active

OUT=ROOT/'outputs/court_registration_v2/multicourt_pipeline_20261109'
BATCH=DATA/'batches/phase3b_five_videos_20261109'
NEW={'test5.mp4':[0,70,141,235]}
PLAN={'test1.mp4':[0,52,86,137],'test2.mp4':[0,71,141,212],**NEW}
def rel(p):return str(Path(p).relative_to(ROOT)).replace('\\','/')
def create(p,d):
    if p.exists():raise FileExistsError('Preserving existing input: '+str(p))
    write_json(p,d)


def sheet(entries,destination):
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    canvas=Image.new('RGB',(1920,((len(entries)+3)//4)*345),'#14212d');draw=ImageDraw.Draw(canvas)
    for i,e in enumerate(entries):
        im=Image.fromarray(cv2.cvtColor(read_image(e['path']),cv2.COLOR_BGR2RGB));im=ImageOps.contain(im,(470,265))
        x=i%4*480;y=i//4*345;canvas.paste(im,(x+5,y+65))
        draw.text((x+8,y+8),f"{e['recording_id']} f{e['frame_index']} | {e['timestamp_seconds']:.3f}s",font=font,fill='white')
        draw.text((x+8,y+34),f"{e['width']}x{e['height']} | manual identity/visibility review",font=small,fill='#ffdc89')
    canvas.save(destination)


def audit_video(m,indices):
    # Test3 is not passed here. Decode all development frames, retain selected only.
    require_active(m, 'Video preparation')
    if m['recording_id']=='test3.mp4':raise ValueError('Held-out frame decoding prohibited')
    cap=cv2.VideoCapture(str(ROOT/m['path']));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    selected={};decoded=0;nonblank=0;last=None;cuts=[];sharp=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        gray=cv2.cvtColor(cv2.resize(im,(320,180)),cv2.COLOR_BGR2GRAY)
        st=float(gray.std());nonblank+=st>3
        if decoded%10==0:sharp.append(float(cv2.Laplacian(gray,cv2.CV_32F).var()))
        if last is not None and float(np.mean(abs(gray.astype(float)-last)))>45:cuts.append(decoded)
        if decoded in indices:selected[decoded]=im.copy()
        last=gray.astype(float);decoded+=1
    cap.release()
    assert decoded==m['frames'] and set(selected)==set(indices)
    return selected,dict(decoded_frames=decoded,nonblank_frames=nonblank,blank_frames=decoded-nonblank,
        abrupt_change_candidates=cuts,median_small_preview_sharpness=float(np.median(sharp)),
        selected_for_manual_geometry_review=len(indices),
        qualification='Nonblank count is NOT a semantic usable-ground-truth count. Selected frames visually checked; partial/occluded landmarks remain manual.')


def main():
    if BATCH.exists():raise FileExistsError('Batch exists; do not overwrite annotation work')
    protected=read_json(OUT/'protected_before.json');inventory=read_json(OUT/'video_inventory.json')
    for p,h in protected.items():
        if digest(p)!=h:raise ValueError('Protected file changed: '+p)
    # Refer to earlier test1/test2 images and drafts with exact unchanged entries.
    previous=read_json(DATA/'batches/phase3b_new_videos_20261109/manifest.json')['images']
    entries=deepcopy(previous);video_audits=[];registrations=[]
    old_roles=read_json(DATA/'batches/phase3b_new_videos_20261109/split_proposal.json')['records']
    groups=[dict(court_group_id='local_court_recordings_unverified',split='train',identity_confirmed=True,
        physical_aliases=['new_collection_same_physical_court'],usage_status='unverified',usage_evidence=None,
        reason='Court A: five reviewed same-venue images; no invented permission declaration')]
    for m in inventory:
        name=m['recording_id']
        source_group=next((r for r in old_roles if r['recording_id']==name),None)
        gid=source_group['court_group_id'] if source_group else 'provisional_pexels_'+('10721054' if name=='test4.mp4' else '18884168')+'_court'
        group=dict(court_group_id=gid,recording_id=name,source_sha256=m['sha256'],split='test' if name=='test3.mp4' else 'quarantine' if name=='test2.mp4' else 'validation' if name=='test5.mp4' else 'train',
            requested_candidate_split='validation' if name=='test2.mp4' else None,
            identity_confirmed=False,physical_aliases=[],usage_status='explicit_restriction_pending_authorization' if name=='test2.mp4' else 'unverified',usage_evidence=None,
            source_path=m['path'],source_url=m['download_metadata']['hosturl'],
            provenance=source_group['provenance'] if source_group else dict(provider='Pexels',source_asset_page_url=None,venue_name=None,authorization='unverified'),
            court_standard='unknown',dimensions_m=None,
            appearance={'test1.mp4':'outdoor red surface, aerial moving view','test2.mp4':'indoor wood, blue key, moving view','test3.mp4':'older outdoor overhead view (user description only)',
                        'test4.mp4':'grayscale brick gym, multi-sport lines','test5.mp4':'professional-game crowd, red paint, NBA-consistent features'}[name],
            identity_note='Appearance suggests distinct scene but does not prove independent physical venue; group/aliases require review')
        reason=exclusion_reason(group)
        if reason:
            group.update(split='excluded_by_user',status='excluded_by_user',exclusion_reason=reason)
            groups.append(group);continue
        if name=='test3.mp4':
            group.update(held_out=True,prior_selection_preview=True,decoding_this_phase=False,
                camera_motion='not inspected',usable_frames='not assessed under held-out embargo',
                heldout_claim='excluded from model development after user selection; not pristine never-seen test')
            groups.append(group);continue
        frames,audit=audit_video(m,PLAN[name]);audit['recording_id']=name;video_audits.append(audit)
        reference=PLAN[name][0]
        for f in PLAN[name][1:]:registrations.append(dict(recording_id=name,source_frame=reference,target_frame=f,**register(frames[reference],frames[f])))
        if name in NEW:
            for f in NEW[name]:
                image_id=f'multicourt_{Path(name).stem}_f{f:06d}'
                for folder in ('drafts','annotations','suggestions'):
                    if (DATA/folder/(image_id+'.json')).exists():raise FileExistsError(image_id)
                image_path=BATCH/'images'/f'{Path(name).stem}_f{f:06d}.png';save_png(image_path,frames[f])
                assert np.array_equal(frames[f],read_image(image_path))
                e=dict(image_id=image_id,path=rel(image_path),sha256=digest(image_path),width=m['width'],height=m['height'],
                    court_id=gid,recording_id=name,frame_index=f,timestamp_seconds=f/m['fps'],
                    source=dict(kind='video_frame',video=name,path=m['path'],video_sha256=m['sha256'],frame_index=f,fps=m['fps'],
                        total_frames=m['frames'],original_resolution=[m['width'],m['height']],source_url=group['source_url'],authorization_status='unverified',
                        rotation_applied_degrees=0,native_to_annotation_pixel_transform=np.eye(3,dtype=int).tolist()),
                    camera_angle_id=Path(name).stem+'_one_recording',role=group['split']+'_candidate',
                    selection_reason=('Near-stationary camera; different player occlusions, not independent court views' if name=='test4.mp4' else
                        'Moving professional game view; changing players and visible red-paint boundary; partial markings may remain hidden'))
                d=empty_annotation(e);d['notes']='Independent draft; no physical court standard/dimensions or end/side identity assumed. Manual stripe-edge and occlusion review required.'
                validate(d,check_image=True);create(DATA/'drafts'/(image_id+'.json'),dict(base_sha256=None,document=d));entries.append(e)
        groups.append(group)
    active_entries=[e for e in entries if e['recording_id']!='test2.mp4']
    create(BATCH/'manifest.json',dict(schema_version=2,policy='Color development only; test4 excluded_by_user, test2 quarantined, test3 held out.',images=active_entries,
        quarantined_images=[e for e in entries if e['recording_id']=='test2.mp4']))
    for name in PLAN:create(BATCH/f'manifest_{Path(name).stem}.json',dict(schema_version=2,images=[e for e in entries if e['recording_id']==name]))
    # Anonymous edge candidates only for ONE seed per unrestricted new court.
    assist=[]
    for name in ('test1.mp4','test5.mp4'):
        e=next(e for e in entries if e['recording_id']==name);suggest=unassigned_edges(read_image(e['path']))
        dst=DATA/'suggestions'/(e['image_id']+'.json')
        create(dst,dict(image_sha256=e['sha256'],suggestions=suggest['suggestions']))
        assist.append(dict(image_id=e['image_id'],**suggest))
        im=read_image(e['path']);small=cv2.resize(im,(960,round(im.shape[0]*960/im.shape[1])))
        for i,item in enumerate(suggest['suggestions']):
            p=np.round(np.asarray(item['pixels'])*960/im.shape[1]).astype(np.int32);cv2.line(small,tuple(p[0]),tuple(p[1]),(0,220,255),2)
            cv2.putText(small,str(i+1),tuple(p[0]),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
        save_png(OUT/(Path(name).stem+'_unassigned_edges.png'),small)
    reviewed=[]
    for p in (DATA/'annotations').glob('*.json'):
        d=read_json(p)
        if d['review_status'] in ('reviewed','verified') and d['image']['court_id']=='local_court_recordings_unverified':validate(d,check_image=True);reviewed.append(d)
    assert len(reviewed)==5
    registry=dict(schema_version=2,groups=groups,images=[d['image'] for d in reviewed]+entries,
        frozen=False,test_images_excluded=True,policy='Court A/test1 train; test5 provisional validation; test4 excluded_by_user; test2 quarantined; test3 reserved. No automatic usage/venue approval.')
    create(BATCH/'learning_registry.json',registry)
    records,issues=collect(registry);ready=readiness(registry,records)
    create(OUT/'training_readiness.json',dict(**ready,annotation_issues=issues,reviewed_target_inventory=records))
    create(OUT/'video_decode_audit.json',video_audits);create(OUT/'registration_checks.json',registrations);create(OUT/'unassigned_assistance.json',assist)
    # Real same-recording benchmark, using held-back target annotations solely for QC.
    pilot=next(d for d in reviewed if d['image']['frame_index']==0 and d['image']['recording_id']=='IMG_3110.MOV')
    results=[]
    for target in reviewed:
        if target['image']['recording_id']!='IMG_3110.MOV' or target['image']['frame_index']==0:continue
        doc,diag=propose(pilot,target['image'],read_image(pilot['image']['path']),read_image(target['image']['path']))
        pts=[]
        for role in ('paint_baseline.side_0','paint_baseline.side_1','paint_freethrow.side_0','paint_freethrow.side_1'):
            f=doc['features']['end_0.'+role];pts.append(f['pixels'][0] if f['pixels'] else [np.nan,np.nan])
        row=dict(image_id=target['image']['image_id'],court_group=target['image']['court_id'],width=target['image']['width'],height=target['image']['height'],targets=targets(target))
        metric=image_metrics(pts,row);results.append(dict(target_frame=target['image']['frame_index'],metrics=metric,**diag))
        im=read_image(target['image']['path']);s=960/im.shape[1];im=cv2.resize(im,(960,round(im.shape[0]*s)))
        for xy,t in zip(pts,row['targets']['xy']):
            if t is not None:cv2.circle(im,tuple(np.round(np.array(t)*s).astype(int)),5,(0,255,0),2)
            if np.isfinite(xy).all():cv2.drawMarker(im,tuple(np.round(np.array(xy)*s).astype(int)),(0,0,255),cv2.MARKER_CROSS,14,2)
        save_png(OUT/f"court_A_registration_f{target['image']['frame_index']}.png",im)
        create(OUT/f"court_A_proposed_f{target['image']['frame_index']}.json",doc)
    create(OUT/'court_A_propagation_evaluation.json',results)
    sheet(active_entries,OUT/'development_contact_sheet.png')
    for name in PLAN:sheet([e for e in entries if e['recording_id']==name],OUT/(Path(name).stem+'_selected.png'))
    # No existing v2 file, previous draft, reviewed image or legacy code changed.
    assert all(digest(p)==h for p,h in protected.items())
    create(OUT/'preparation_checks.json',dict(status='PASS',development_entries=len(active_entries),new_native_images=sum(map(len,NEW.values())),previous_images_reused=8,
        protected_files_unchanged=len(protected),confirmed_new_features=0,test3_decoded_frames=0,
        known_usable_reviewed_images=5,new_images_needing_manual_review=len(active_entries),can_train=ready['can_train']))
    print(json.dumps(read_json(OUT/'preparation_checks.json'),indent=2))


if __name__=='__main__':main()
