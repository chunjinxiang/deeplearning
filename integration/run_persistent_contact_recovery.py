"""Replay one fixed alternative on cached observations, without model inference."""
from collections import Counter
from copy import deepcopy
import json
from integration.calibrate_recorded import ROOT,read,save,digest
from integration.extend_recorded import verify_inputs
from integration.run_pose_contact_probe import load_inputs
from integration.remaining_location_audit import observe
from integration.persistent_contact_recovery import POLICY,check_at,recovery_probe


def main():
    _,_,weights=verify_inputs()
    baseline,samples,protected=load_inputs()
    original=deepcopy(baseline)
    for name in ['integration/reviews/contact_reference_v1.json',
                 'integration/persistent_contact_recovery.py','courtvision/backend/temporal.py',
                 'integration/remaining_location_audit.py']:
        protected[ROOT/name]=digest(ROOT/name)
    reference=read(ROOT/'integration/reviews/contact_reference_v1.json')
    assert reference['source_sha256']==baseline['source_sha256']
    fps=baseline['fps'];records=[];by_id={r[0]['shot_id']:r for r in samples}
    for record,frames,boxes,points,start in samples:
        result=recovery_probe(record,frames,boxes,points,start,fps)
        records.append(dict(shot_id=record['shot_id'],already_mapped=record['court']['xy'] is not None,**result))
    reviewed=[]
    # Labels are used for reporting only. Check each frame using its past, not
    # the known end of its review interval or the annotation's contact category.
    for window in reference['windows']:
        record,frames,boxes,points,start=by_id[window['shot_id']]
        for label in window['frame_labels']:
            f=label['frame'];check=check_at(f,frames,boxes,points,fps)
            row=observe(f,frames.get(f),boxes.get(f),points.get(f))
            eligible=row['state']=='contact_suppressed' and 'prolonged_contact_uncertainty' in row['backend_reasons']
            reviewed.append(dict(shot_id=window['shot_id'],window_id=window['window_id'],**label,
                backend_accepted=row['state']=='accepted',eligible_warning=eligible,
                stability_pass=check['passed'],recovery_candidate=bool(eligible and check['passed']),
                check=check))
    summary=[]
    for label in ['grounded','airborne','uncertain']:
        rr=[r for r in reviewed if r['contact']==label]
        summary.append(dict(contact=label,n=len(rr),backend_accepted=sum(r['backend_accepted'] for r in rr),
            eligible_warning=sum(r['eligible_warning'] for r in rr),
            stability_pass=sum(r['stability_pass'] for r in rr),
            recovery_candidate=sum(r['recovery_candidate'] for r in rr)))
    assert baseline==original
    assert all(r['status']=='unchanged' for r in records if r['already_mapped'])
    result=dict(schema_version='courtvision.persistent_contact_recovery.v1',policy=POLICY,
        thresholds_tuned_after_first_run=False,records=records,reviewed_frames=reviewed,contact_summary=summary,
        visibility_summary=[dict(visibility=v,n=sum(r['visibility']==v for r in reviewed),
            recovery_candidate=sum(r['visibility']==v and r['recovery_candidate'] for r in reviewed))
            for v in ['clear','partly_obscured']],
        failure_counts=dict(Counter(r['check']['reason'] for r in reviewed if not r['stability_pass'])),
        active_locations=baseline['summary']['court_locations_available'],promoted_locations=0,
        existing_mapped_preserved=sum(r['already_mapped'] for r in records),
        input_sha256={p.relative_to(ROOT).as_posix():h for p,h in protected.items()},
        limitations=[
            'Alternative designed after the visual reference review; these are development diagnostics, not independent test accuracy.',
            'Labels are provisional assistant visual judgements on correlated frames from five shots.',
            'Stability and joint confidence do not prove sole-floor contact; long jumps or static occlusion errors may still fool this check.',
            'The reference does not establish physical court-coordinate accuracy or fully hidden-foot safety.',
            'Whole support may precede the annotated attempt; the candidate point must be inside the attempt and before release.',
            'Only existing cached detections and poses are used. No model, active snapshot or threshold sweep.',
            'All candidates remain offline; after-release review frames cannot become shooting positions.'])
    target=ROOT/'integration/results/persistent_contact_recovery_v1.json'
    if target.exists():assert read(target)==result,'Changed evidence requires a new version.'
    else:save(target,result)
    for p,h in protected.items():assert digest(p)==h,str(p)
    for name,h in weights.items():assert digest(ROOT/name)==h,name
    print(json.dumps(summary,indent=2))
    for row in records:
        if not row['already_mapped']:
            print(row['shot_id'],row['status'],row['reason'],row.get('position_frame'))
            if row['shot_id'] in ['all_frames_003','all_frames_028']:
                print(json.dumps(row.get('check',row.get('checks',[])[:1]),indent=2))
    print('39 mapped records preserved; no candidates promoted; all models unchanged.')


if __name__=='__main__':main()
