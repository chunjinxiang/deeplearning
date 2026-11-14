"""Run the fixed pose-contact hypothesis on saved evidence for all 44 attempts."""
from copy import deepcopy
import json
import numpy as np
from integration.calibrate_recorded import ROOT,read,save,digest
from integration.extend_recorded import verify_inputs
from integration.pose_contact_probe import POLICY,probe


def load_inputs():
    snapshot=ROOT/'integration/results/combined_recorded_v6.json'
    baseline=read(snapshot)
    query_path=ROOT/'outputs/integration_full_recorded_v1/pose_selection.json'
    queries={q['shot_uid']:q for q in read(query_path)['queries']}
    protected={snapshot:digest(snapshot),query_path:digest(query_path)}
    for relative,expected in baseline['input_sha256'].items():
        assert digest(ROOT/relative)==expected,relative
    runs=[]
    for folder in ['integration_court_release_v1','integration_court_release_restart_v1',
                   'integration_full_recorded_v1/court','integration_full_recorded_v1/court_restart_9120']:
        paths=list((ROOT/'outputs'/folder/'backend').rglob('frames.jsonl'))
        assert paths,folder
        for p in paths:
            protected[p]=digest(p)
            with p.open() as stream:frames={r['frame_index']:r for r in map(json.loads,stream)}
            runs.append(frames)
            if folder=='integration_full_recorded_v1/court':default_run=frames
    samples=[]
    for record in baseline['records']:
        sid=record['shot_id'];release=record['shooter']['release_frame'];track=record['shooter']['track_id']
        matches=[r for r in runs if release in r and any(p['association'].get('id')==track and track
            for p in r[release]['players'])]
        # No inferred identity for shot 40: the probe will explicitly abstain.
        assert len(matches)<=1,(sid,'ambiguous run')
        frames=matches[0] if matches else default_run
        path=ROOT/f'outputs/integration_full_recorded_v1/pose_keypoints/{sid}.npz'
        protected[path]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            boxes={int(f):b.copy() for f,b in zip(z['frame_indices'],z['boxes'])}
            points={int(f):p.copy() for f,p in zip(z['frame_indices'],z['keypoints'])}
        samples.append((record,frames,boxes,points,queries[sid]['start_frame']))
    return baseline,samples,protected


def main():
    _,_,weights=verify_inputs()
    baseline,samples,protected=load_inputs()
    outcomes=[]
    for record,frames,boxes,points,start in samples:
        result=probe(record,frames,boxes,points,start,baseline['fps'])
        # Shadow check deliberately ignores the suppression prerequisite, to see
        # where the kinematic signature appears in already mapped shots as well.
        shadow=probe(record,frames,boxes,points,start,baseline['fps'],require_suppression=False)
        outcomes.append(dict(shot_id=record['shot_id'],already_mapped=record['court']['xy'] is not None,
                             recovery_probe=result,shadow_probe=shadow))
        print(record['shot_id'],result['status'],result['reason'],'shadow:',shadow['status'])
        if record['shot_id'].endswith(('_003','_028')):
            for w in result.get('windows',[]):print(json.dumps(w))
    result=dict(schema_version='courtvision.pose_contact_probe.v1',policy=deepcopy(POLICY),
        thresholds_tuned_after_first_run=False,records=outcomes,
        baseline_locations=baseline['summary']['court_locations_available'],promoted_locations=0,
        input_sha256={p.relative_to(ROOT).as_posix():h for p,h in protected.items()},
        limitations=['Candidate experiment only: all active records remain unchanged.',
            'Pose-supported leg extension is a heuristic, not measured or learned ground contact.',
            'Image warp uses a planar camera approximation; no pose joint is projected as a floor point.',
            'Shadow positives are not correctness labels or ground-contact accuracy measurements.'])
    out=ROOT/'outputs/integration_pose_contact_v1';out.mkdir(parents=True,exist_ok=True)
    target=out/'probe.json'
    if target.exists():assert read(target)==result,'Changed experiment needs a new version.'
    else:save(target,result)
    summary=dict(schema_version=result['schema_version'],policy=result['policy'],
        tested_attempts=len(outcomes),already_mapped_preserved=sum(r['already_mapped'] for r in outcomes),
        missing_candidates=sum(not r['already_mapped'] and r['recovery_probe']['status']=='candidate' for r in outcomes),
        mapped_shadow_candidates=sum(r['already_mapped'] and r['shadow_probe']['status']=='candidate' for r in outcomes),
        promoted_locations=0,active_locations=baseline['summary']['court_locations_available'],
        active_snapshot_unchanged=True,thresholds_tuned_after_first_run=False,
        input_sha256=result['input_sha256'],limitations=result['limitations'],
        records=[dict(shot_id=r['shot_id'],already_mapped=r['already_mapped'],
            recovery_status=r['recovery_probe']['status'],recovery_reason=r['recovery_probe']['reason'],
            shadow_status=r['shadow_probe']['status']) for r in outcomes],
        target_evidence=[r for r in outcomes if r['shot_id'] in ('all_frames_003','all_frames_028')])
    summary_path=ROOT/'integration/results/pose_contact_probe_v1.json'
    if summary_path.exists():assert read(summary_path)==summary
    else:save(summary_path,summary)
    for p,h in protected.items():assert digest(p)==h,str(p)
    for relative,h in weights.items():assert digest(ROOT/relative)==h,relative
    print('All inputs, trained weights and active snapshot unchanged.')


if __name__=='__main__':main()
