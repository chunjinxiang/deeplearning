"""Read-only evidence audit for locations withheld after the recorded review.

No coordinate is created, no snapshot is changed and no models are run.
Run: python -m integration.remaining_location_audit
"""
from copy import deepcopy
import json
import math
import numpy as np

from integration.calibrate_recorded import ROOT, read, save, digest
from integration.pre_release_location import POLICY
from integration.release_matching import match_box

OUT = ROOT / 'outputs/integration_remaining5_v1'


def stable_blocks(rows, release, start, fps):
    """Count supported blocks before release; never use later evidence or bridge IDs.

    Diagnostic only. Uses the existing stability thresholds, but does not pretend
    stable image points prove floor contact or independently establish identity.
    """
    by_frame = {r['frame']: r for r in rows}
    last = by_frame.get(release)
    if not last or not last['reliable'] or not last['track_id']:
        return []
    count = max(3, math.ceil(POLICY['stable_seconds'] * fps))
    first = max(start, release - math.floor(POLICY['max_age_seconds'] * fps))
    continuous = {}
    for f in range(release, first-1, -1):
        r = by_frame.get(f)
        if (not r or not r['registration_valid'] or not r['reliable'] or
                r['track_id'] != last['track_id'] or r['scope'] != last['scope']):
            break
        continuous[f] = r
    blocks = []
    for end in range(release-1, first+count-2, -1):
        fs = list(range(end-count+1,end+1))
        if any(f not in continuous or continuous[f]['state'] != 'accepted' for f in fs):
            continue
        rr = [continuous[f] for f in fs]
        feet = np.asarray([r['footpoint'] for r in rr],float)
        xy = np.asarray([r['raw_xy'] for r in rr],float)
        height = float(np.median([r['body_height'] for r in rr]))
        if not height > 0 or not np.isfinite(feet).all() or not np.isfinite(xy).all():
            continue
        if (np.linalg.norm(np.ptp(feet,axis=0))/height <= POLICY['max_footpoint_span_body_heights'] and
                np.linalg.norm(np.ptp(xy,axis=0)) <= POLICY['max_local_span']):
            blocks.append(fs)
    return blocks


def observe(frame, row, box, points):
    result = dict(frame=frame, state='missing', registration_valid=False, scope=None,
                  track_id=None, reliable=False, footpoint=None, raw_xy=None,
                  body_height=None, backend_reasons=[], best_iou=0., margin=0.,
                  both_ankles_visible=False, ankle_confidence=None)
    if points is not None and np.asarray(points).shape == (17,3):
        ankles=np.asarray(points)[[15,16]]
        if np.isfinite(ankles).all():
            result['ankle_confidence']=float(ankles[:,2].min())
            result['both_ankles_visible']=bool((ankles[:,2]>=.5).all())
    if row is None:return result
    result['scope']=[row[k] for k in ('source_sha256','session_id','run_id','calibration_id')]
    result['registration_valid']=bool(row['registration']['valid'])
    if not result['registration_valid']:
        result['state']='registration_unavailable';return result
    if box is None:return result
    m=match_box(box,row['players'])
    result.update(best_iou=m['best_iou'],margin=m['margin'])
    if m['status']!='box_matched':
        result['state']='no_unique_box_match';return result
    p=row['players'][m['player_index']];a=p.get('association',{});e=p.get('position_estimate',{})
    result.update(track_id=a.get('id'),reliable=bool(a.get('reliable')),footpoint=p.get('footpoint'),
        raw_xy=p.get('court_xy'),body_height=p['xyxy'][3]-p['xyxy'][1],
        backend_reasons=e.get('reasons',[]))
    if not result['reliable']:result['state']='identity_unreliable'
    elif 'outside_local_support' in p.get('reasons',[]):result['state']='outside_support'
    elif e.get('status')=='suppressed':result['state']='contact_suppressed'
    elif (e.get('status')=='estimated' and e.get('court_xy') is not None and
          p.get('mapping_status') in ('mapped','mapped_extrapolated')):result['state']='accepted'
    else:result['state']='position_unavailable'
    return result


def main():
    snapshot=ROOT/'integration/results/combined_recorded_v6.json'
    review_path=ROOT/'integration/reviews/unmapped_batch_v1.json'
    query_path=ROOT/'outputs/integration_full_recorded_v1/pose_selection.json'
    baseline=read(snapshot); review=read(review_path)
    protected={snapshot:digest(snapshot),review_path:digest(review_path),query_path:digest(query_path)}
    for name,wanted in review['input_sha256'].items():
        assert digest(ROOT/name)==wanted,name
    queries={q['shot_uid']:q for q in read(query_path)['queries']}
    wanted={r['shot_id']:r for r in baseline['records'] if r['court']['xy'] is None}
    entries={e['shot_id']:e for e in review['entries']}
    assert len(wanted)==5
    paths=[ROOT/p for p in review['input_sha256'] if p.endswith('frames.jsonl')]
    runs=[]
    for path in paths:
        protected[path]=digest(path)
        with path.open() as stream:runs.append({r['frame_index']:r for r in map(json.loads,stream)})
    prior=read(ROOT/'integration/reviews/shot_003_identity_v1.json')
    prior_path=(ROOT/prior['court_frames_path']).resolve()
    summaries=[];details=[]
    for sid,record in wanted.items():
        e=entries[sid];release=e['release_frame'];q=queries[sid]
        run_index=next(i for i,p in enumerate(paths) if (p.resolve()==prior_path)==(sid==prior['shot_id']))
        frames=runs[run_index]
        cache=ROOT/f'outputs/integration_full_recorded_v1/pose_keypoints/{sid}.npz'
        protected[cache]=digest(cache)
        with np.load(cache,allow_pickle=False) as z:
            boxes={int(f):b for f,b in zip(z['frame_indices'],z['boxes'])}
            points={int(f):p for f,p in zip(z['frame_indices'],z['keypoints'])}
        # Later frames are diagnosis only, explicitly excluded from stable_blocks.
        rows=[observe(f,frames.get(f),boxes.get(f),points.get(f))
              for f in range(max(min(boxes),release-60),min(max(boxes),release+30)+1)]
        eligible=[r for r in rows if max(q['start_frame'],release-15)<=r['frame']<release]
        blocks=stable_blocks(rows,release,q['start_frame'],baseline['fps'])
        post=next((r['frame'] for r in rows if r['frame']>release and r['state']=='accepted'),None)
        release_row=next(r for r in rows if r['frame']==release)
        # How long has this release track already been suppressed? Search the saved
        # run, not a newly reset backend. A reset is not evidence of landing.
        suppression_start=None
        if release_row['state']=='contact_suppressed':
            for f in range(release,min(frames)-1,-1):
                rr=frames.get(f)
                if (rr is None or rr['frame_index']!=f or not rr['registration']['valid'] or
                        [rr[k] for k in ('source_sha256','session_id','run_id','calibration_id')] != release_row['scope']):break
                pp=[] if rr is None else [p for p in rr['players']
                    if p.get('association',{}).get('id')==release_row['track_id'] and
                    p['association'].get('reliable')]
                if len(pp)!=1 or pp[0].get('position_estimate',{}).get('status')!='suppressed':break
                suppression_start=f
        summaries.append(dict(shot_id=sid,shot_number=e['shot_number'],release_frame=release,
            recent_frames=len(eligible),accepted_recent_frames=sum(r['state']=='accepted' for r in eligible),
            stable_supported_blocks=len(blocks),required_stable_frames=math.ceil(POLICY['stable_seconds']*baseline['fps']),
            release_state=release_row['state'],release_track=release_row['track_id'],
            ankles_visible_recent_frames=sum(r['both_ankles_visible'] for r in eligible),
            first_accepted_later_frame=post,
            later_delay_seconds=None if post is None else (post-release)/baseline['fps'],
            suppression_start_frame=suppression_start,
            suppression_age_seconds=None if suppression_start is None else (release-suppression_start)/baseline['fps'],
            location_added=False))
        details.append(dict(shot_id=sid,release_frame=release,start_frame=q['start_frame'],rows=rows,stable_blocks=blocks))
    result=dict(schema_version='courtvision.remaining_location_audit.v1',summary=summaries,
        baseline_locations=baseline['summary']['court_locations_available'],locations_added=0,
        policy=deepcopy(POLICY),input_sha256={p.relative_to(ROOT).as_posix():h for p,h in protected.items()},
        limitations=['Read-only audit. All 44 records and model weights remain unchanged.',
            'Ankle visibility is not verified floor contact; no ankle was projected into a court location.',
            'Later observations are diagnostic only; they cannot be substituted for release locations.',
            'Accepted backend points alone do not prove ground contact after a track restart.'])
    target=ROOT/'integration/results/remaining_location_audit_v1.json'
    if target.exists():assert read(target)==result,'Changed evidence needs a new audit version.'
    else:save(target,result)
    OUT.mkdir(parents=True,exist_ok=True);save(OUT/'frame_evidence.json',details)
    for p,h in protected.items():assert digest(p)==h,str(p)
    assert read(snapshot)==baseline
    for s in summaries:print(json.dumps(s))
    print('No snapshot/app/model changes. Current coverage remains 39/44.')


if __name__=='__main__':main()
