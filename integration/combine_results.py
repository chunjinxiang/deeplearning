"""Prepare one app-facing record per shot from frozen, separately owned outputs.

This is data integration, not a new fused model or an arbitrary-video runner.
Run in the integration environment: python -m integration.combine_results
"""
from copy import deepcopy
import math

from integration.calibrate_recorded import ROOT, read, save, digest
from integration.bridge import tick_to_source_frame


def index_unique(rows, field):
    indexed = {r[field]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate {field}; do not attach results by row order.')
    return indexed


def combine(shooting, poses, court, source_sha256, fps):
    """Join exact source + shot IDs. Missing modules remain explicitly missing."""
    shots = index_unique(shooting, 'prediction_id')
    pose_by_id = index_unique(poses['events'], 'shot_id')
    court_by_id = index_unique(court['rows'], 'shot_id')
    if poses['source_sha256'] != source_sha256 or court['source_sha256'] != source_sha256:
        raise ValueError('Components belong to different source videos.')
    if not set(pose_by_id).issubset(shots) or not set(court_by_id).issubset(shots):
        raise ValueError('Component contains an unknown shot ID.')
    result = []
    for sid, s in shots.items():
        outcome = 'unknown' if s['predicted'] == 'insufficient track' else s['predicted']
        if outcome not in {'made','missed','unknown'}:
            raise ValueError('Unexpected outcome; never convert it silently to missed.')
        p, c = pose_by_id.get(sid), court_by_id.get(sid)
        pose = dict(status='not_processed', model='v1-upper', consistency_score=None,
                    feedback=None, reason='Outside the six-query pose check.',
                    interpretation='Consistency with provisional reference shots; not correctness or made probability.')
        if p is not None:
            if p['source_sha256'] != source_sha256:
                raise ValueError('Pose event has the wrong source.')
            card = p.get('card', {})
            score = card.get('score') if p['status'] == 'scored_provisional_profile' else None
            if score is not None and (not math.isfinite(score) or not 0 <= score <= 100):
                raise ValueError('Invalid form consistency score.')
            pose.update(status=p['status'], consistency_score=score,
                        feedback=card.get('sentence') if score is not None else None,
                        reason=p.get('reason',''), identity_basis=p.get('identity_basis'))
        shooter = dict(status='not_processed', player=None, track_id=None,
                       identity_basis=None, release_frame=None)
        location = dict(status='not_processed', xy=None, coordinate_system='local_paint_unit_v1',
                        reason='Outside the six-shot court integration check.',
                        units='unitless', physical_dimensions_verified=False)
        if c is not None:
            if c['outcome'] != outcome:
                raise ValueError('Court integration must not rewrite the shooting outcome.')
            if p is not None and p.get('release_frame') is not None and p['release_frame'] != c['release_frame']:
                raise ValueError('Pose and court release frames disagree.')
            xy = c['court_xy']
            mapped = c['mapping_status'] in {'mapped','mapped_extrapolated'}
            if mapped != (xy is not None):
                raise ValueError('Mapping availability contradicts coordinates.')
            if xy is not None and (not c['court_track'] or len(xy)!=2 or not all(math.isfinite(v) for v in xy)):
                raise ValueError('A location requires a reliable identity and finite coordinates.')
            shooter.update(status=c['identity_status'], player=c['pose_player'], track_id=c['court_track'],
                           identity_basis=c.get('identity_basis','annotation_assisted'), release_frame=c['release_frame'])
            location.update(status=c['mapping_status'], xy=deepcopy(xy), reason=c['reason'])
        result.append(dict(shot_id=sid, source_sha256=source_sha256,
                           shooting=dict(outcome=outcome, model='combined_gru_17_29_43_v1',
                                         decision_frame=tick_to_source_frame(s['emitted_tick'],fps),
                                         reason=s.get('reason'), probabilities_calibrated=False),
                           shooter=shooter, pose=pose, court=location))
    return dict(schema_version='courtvision.combined_recorded.v1', source_sha256=source_sha256,
                mode='recorded_development_replay', fps=fps, records=result,
                summary=dict(attempts=len(result),
                    made=sum(r['shooting']['outcome']=='made' for r in result),
                    missed=sum(r['shooting']['outcome']=='missed' for r in result),
                    unknown=sum(r['shooting']['outcome']=='unknown' for r in result),
                    shooters_matched=sum(r['shooter']['track_id'] is not None for r in result),
                    pose_feedback_available=sum(r['pose']['consistency_score'] is not None for r in result),
                    court_locations_available=sum(r['court']['xy'] is not None for r in result)),
                limitations=['Availability is integration coverage, not model accuracy.',
                             'Pose and court processing currently cover only the first six attempts.',
                             'Shot 3 identity is user-confirmed; its form score and location remain unavailable.',
                             'Pose feedback does not modify the GRU outcome. No pose/outcome fusion was trained.',
                             'Paint coordinates are estimates, not metres or two/three-point labels.',
                             'Calibration restarted manually; frame gap 95-299 remains unmapped.'])


def main():
    replay = ROOT/'outputs/live_development_replay_v1'
    pose_path = ROOT/'outputs/integration_recorded_v1/pose_sidecar.json'
    court_path = ROOT/'integration/results/court_release_v2.json'
    protocol = read(replay/'protocol.json')
    complete = read(replay/'complete.json')
    for name in ['protocol.json','all_frames_events.json']:
        assert digest(replay/name)==complete['files'][name], name
    court = read(court_path)
    for path,wanted in court['identity_review']['input_sha256'].items():
        assert digest(ROOT/path)==wanted, path
    protected = dict(court['verification']['shooting_verification']['protected_assets'],
                     **court['verification']['preservation']['pose_assets_sha256'])
    for path,wanted in protected.items():assert digest(ROOT/path)==wanted,path
    payload = combine(read(replay/'all_frames_events.json'),read(pose_path),court,protocol['video_sha256'],protocol['source_fps'])
    paths=[replay/'all_frames_events.json',replay/'protocol.json',pose_path,court_path]
    payload['input_sha256']={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    out=ROOT/'integration/results/combined_recorded_v1.json'
    if out.exists():assert read(out)==payload,'Changed source results: create a new version.'
    else:save(out,payload)
    visualize(payload)
    print(payload['summary'])
    print('Saved combined result contract. No training, inference, rescoring or model changes.')


def visualize(payload):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    selected=[r for r in payload['records'] if r['shooter']['status']!='not_processed']
    values=[]
    for r in selected:
        values.append([1,int(r['shooter']['track_id'] is not None),int(r['pose']['consistency_score'] is not None),
                       2 if r['court']['status']=='mapped_extrapolated' else int(r['court']['xy'] is not None)])
    fig,(left,right)=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.2,1]})
    left.imshow(np.array(values),cmap=ListedColormap(['#d9dce2','#4a9e87','#e5b55b']),vmin=0,vmax=2,aspect='auto')
    left.set_xticks(range(4),['Shot outcome','Shooter ID','Pose feedback','Court location'])
    left.set_yticks(range(len(selected)),['Shot '+str(int(r['shot_id'].split('_')[-1])) for r in selected])
    for i,row in enumerate(values):
        for j,v in enumerate(row):left.text(j,i,'Extrapolated' if v==2 else ('Available' if v else 'Withheld'),ha='center',va='center',fontsize=9)
    left.set_title('First six attempts: independent component availability')
    left.legend(handles=[Patch(color='#4a9e87',label='Available'),Patch(color='#e5b55b',label='Extrapolated'),Patch(color='#d9dce2',label='Withheld')],loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,fontsize=9)
    summary=payload['summary'];counts=[summary['attempts'],summary['shooters_matched'],summary['pose_feedback_available'],summary['court_locations_available']]
    bars=right.barh(['Shooting outcomes','Matched shooters','Pose feedback','Court locations'],counts,color=['#4676a4','#4a9e87','#4a9e87','#4a9e87'])
    right.bar_label(bars,padding=3);right.set_xlim(0,summary['attempts']+6);right.invert_yaxis()
    right.set_xlabel(f"Available records across {summary['attempts']} saved attempts")
    right.set_title('Whole-recording coverage\nRemaining 38 not pose/court processed',fontsize=11)
    fig.suptitle('Combined recorded evidence — coverage, not accuracy or real-time readiness',fontsize=13)
    fig.tight_layout();fig.savefig(ROOT/'docs/figures/integration_combined_availability.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
