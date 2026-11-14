"""Compare frozen contact checks with a small provisional visual reference.

No training, threshold tuning, labels derived from predictions, or app changes.
"""
from collections import Counter
import json
import numpy as np
from integration.calibrate_recorded import ROOT, read, save, digest
from integration.run_pose_contact_probe import load_inputs
from integration.remaining_location_audit import observe
from integration.pose_contact_probe import support_metrics, POLICY
from integration.extend_recorded import verify_inputs


def window_reference(labels):
    """Never turn transitions or occlusion into invented physical labels."""
    contacts=[r['contact'] for r in labels]
    if 'airborne' in contacts:return 'contains_airborne'
    if any(c!='grounded' for c in contacts):return 'uncertain_contact'
    if any(r['visibility']!='clear' for r in labels):return 'grounded_partly_obscured'
    return 'grounded_clear'


def classify_window(rows, boxes, points, frames):
    """Evaluate the *whole reviewed interval*, not an earlier cherry-picked block.

    This is an offline window stress check. It is not a new release-location
    decision; windows ending after release cannot establish a causal shot point.
    """
    fs=[r['frame'] for r in rows]
    if not fs or fs!=list(range(fs[0],fs[-1]+1)):
        return dict(status='unavailable',reason='nonconsecutive_reference')
    if any(not r['registration_valid'] or not r['reliable'] or not r['track_id'] for r in rows):
        return dict(status='unavailable',reason='identity_or_registration_unavailable')
    if len({r['track_id'] for r in rows})!=1 or any(r['scope']!=rows[0]['scope'] for r in rows):
        return dict(status='unavailable',reason='identity_or_scope_changed')
    if any(r['raw_xy'] is None for r in rows):
        return dict(status='unavailable',reason='outside_mapping_support')
    if any(f not in boxes or f not in points for f in fs):
        return dict(status='unavailable',reason='pose_missing')
    metric=support_metrics([points[f] for f in fs],[boxes[f] for f in fs],
        [r['footpoint'] for r in rows],[r['raw_xy'] for r in rows],
        [frames[f]['registration']['H_image_to_local'] for f in fs])
    return dict(status='accepted_signature' if metric['passed'] else 'rejected_signature',**metric)


def main():
    _,_,weights=verify_inputs()
    baseline,samples,protected=load_inputs()
    reference_path=ROOT/'integration/reviews/contact_reference_v1.json'
    reference=read(reference_path);protected[reference_path]=digest(reference_path)
    assert reference['source_sha256']==baseline['source_sha256']
    assert digest(ROOT/'videos/practice_session_01_camera_a_first_330s.mov')==reference['source_sha256']
    # Freeze the exact check sources as well as input evidence for reproducibility.
    for p in ['integration/pose_contact_probe.py','courtvision/backend/temporal.py',
              'courtvision/backend/processor.py','integration/remaining_location_audit.py']:
        protected[ROOT/p]=digest(ROOT/p)
    samples={r[0]['shot_id']:r for r in samples}
    frame_results=[];window_results=[];seen=set()
    for window in reference['windows']:
        sid=window['shot_id'];record,frames,boxes,points,start=samples[sid]
        assert [r['frame'] for r in window['frame_labels']]==window['frames']
        rows=[]
        for label in window['frame_labels']:
            f=label['frame'];assert (sid,f) not in seen;seen.add((sid,f))
            row=observe(f,frames.get(f),boxes.get(f),points.get(f));rows.append(row)
            frame_results.append(dict(shot_id=sid,window_id=window['window_id'],**label,
                backend_state=row['state'],backend_accepted=row['state']=='accepted',
                backend_reasons=row['backend_reasons']))
        check=classify_window(rows,boxes,points,frames)
        window_results.append(dict(window_id=window['window_id'],shot_id=sid,frames=window['frames'],
            reference=window_reference(window['frame_labels']),
            ends_after_release=window['frames'][-1]>record['shooter']['release_frame'],
            backend_accepted_frames=sum(r['state']=='accepted' for r in rows),
            pose_check=check))
    by_contact=[]
    for label in ['grounded','airborne','uncertain']:
        rr=[r for r in frame_results if r['contact']==label]
        by_contact.append(dict(visual_contact=label,n=len(rr),backend_accepted=sum(r['backend_accepted'] for r in rr),
                               backend_withheld=sum(not r['backend_accepted'] for r in rr)))
    by_window=[]
    for label in ['grounded_clear','grounded_partly_obscured','contains_airborne','uncertain_contact']:
        rr=[r for r in window_results if r['reference']==label]
        by_window.append(dict(reference_window=label,n=len(rr),
            accepted=sum(r['pose_check']['status']=='accepted_signature' for r in rr),
            rejected=sum(r['pose_check']['status']=='rejected_signature' for r in rr),
            unavailable=sum(r['pose_check']['status']=='unavailable' for r in rr)))
    result=dict(schema_version='courtvision.contact_reference_evaluation.v1',
        reference_sha256=protected[reference_path],frame_count=len(frame_results),window_count=len(window_results),
        shot_count=len({r['shot_id'] for r in window_results}),
        visibility_counts=dict(Counter(r['visibility'] for r in frame_results)),
        backend_by_contact=by_contact,pose_by_window=by_window,windows=window_results,frames=frame_results,
        policy=POLICY,thresholds_changed=False,active_snapshot_changed=False,new_locations=0,
        active_location_count=baseline['summary']['court_locations_available'],
        input_sha256={p.relative_to(ROOT).as_posix():h for p,h in protected.items()},
        limitations=reference['limitations']+[
            'Backend acceptance is availability of a position estimate, not a calibrated contact prediction.',
            'Rejecting a grounded frame is an availability limitation; accepting airborne frames would be a contact-safety failure.',
            'Pose-check counts use complete 12-frame intervals. Mixed intervals contain at least one labelled airborne frame.',
            'Windows after release are stress tests only; no later landing point is substituted for a shot location.'])
    target=ROOT/'integration/results/contact_reference_evaluation_v1.json'
    if target.exists():assert read(target)==result,'Changed evidence requires a new evaluation version.'
    else:save(target,result)
    for p,h in protected.items():assert digest(p)==h,str(p)
    for relative,h in weights.items():assert digest(ROOT/relative)==h,relative
    print(json.dumps(dict(frame_count=result['frame_count'],backend_by_contact=by_contact,
                         pose_by_window=by_window),indent=2))
    print('App remains 39/44. No model, threshold or active record changes.')


if __name__=='__main__':main()
