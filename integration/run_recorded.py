"""Build the recorded integration report after verify_shooting and pose_recorded.

No model is trained here. Reuses actual saved automatic shot events and newly
extracted pose feedback. Without confirmed calibration, locations stay null.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from courtvision.backend.contracts import COORDINATES
from courtvision.backend.shots import ShotContext
from courtvision.backend.shot_chart_rendering import render_shot_artifacts
from integration.bridge import join_recorded
from integration.verify_shooting import digest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/integration_recorded_v1'


def read(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    replay=ROOT/'outputs/live_development_replay_v1'
    verified=read(OUT/'shooting_verification.json')
    protocol=read(replay/'protocol.json')
    events=read(replay/'all_frames_events.json')
    poses=read(OUT/'pose_sidecar.json')
    video=ROOT/'videos/practice_session_01_camera_a_first_330s.mov'
    assert verified['source_sha256']==protocol['video_sha256']==digest(video)
    assert verified['events_sha256']==digest(replay/'all_frames_events.json')
    for path,wanted in verified['protected_assets'].items():
        assert digest(ROOT/path)==wanted
    context=ShotContext(video=SimpleNamespace(sha256=protocol['video_sha256'],fps=protocol['source_fps']),
        start_frame=0,end_frame=protocol['reported_frames']-1,
        get_result=lambda frame:dict(registration=dict(valid=False),players=[]),
        session_id='integration_development',run_id='recorded_v1',data_kind='model_predictions')
    result=join_recorded(events,context,protocol['video_sha256'],poses)
    collection=dict(schema_version='1.1',events=result['events'],source_sha256=protocol['video_sha256'],
        run_id=context.run_id,session_id=context.session_id,analysis_id='combined_gru_pose_v1',
        data_kind='model_predictions',coordinate_system=COORDINATES,frame_range=[context.start_frame,context.end_frame],
        fps=protocol['source_fps'],filename=video.name)
    save(OUT/'joined_events.json',dict(**collection,pose_by_shot=result['pose_by_shot']))
    chart=OUT/'court_artifacts'
    if not chart.exists():render_shot_artifacts(collection,chart,'recorded_v1')
    else:
        assert read(chart/'shot_events_resolved.json')==collection, 'Existing chart has different inputs; version the run.'
    rows=[]
    for e in result['events']:
        p=result['pose_by_shot'].get(e['shot_id'],{})
        rows.append(dict(shot_id=e['shot_id'],outcome=e['outcome'],
            pose_status=p.get('status','outside_six_shot_pose_smoke_test'),
            consistency_score=p.get('card',{}).get('score'),
            release_frame=e['release_frame'],court_status=e['mapping_status'],
            feedback=p.get('card',{}).get('sentence',p.get('reason',''))))
    table=pd.DataFrame(rows);table.to_csv(OUT/'joined_summary.csv',index=False)
    # Visual proof: same recorded shot, ball trajectory + actual selected skeleton.
    from courtvision.pose.extract import EDGES
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    capture=cv2.VideoCapture(str(video))
    for ax,event in zip(axes.flat,events[:6]):
        p=result['pose_by_shot'][event['prediction_id']]
        with np.load(OUT/'pose_keypoints'/f"{event['prediction_id']}.npz",allow_pickle=False) as z:
            frame=p.get('release_frame')
            if frame is None:
                quality=json.loads(str(z['quality']));frame=quality['peak_frame']
            index=int(np.argmin(abs(z['frame_indices']-frame)))
            keypoints=z['keypoints'][index].copy()
        capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=capture.read();assert ok
        im=cv2.resize(im,(1280,720));keypoints[:,:2]/=3
        for a,b in EDGES:
            if np.isfinite(keypoints[[a,b]]).all() and (keypoints[[a,b],2]>.3).all():
                cv2.line(im,tuple(keypoints[a,:2].astype(int)),tuple(keypoints[b,:2].astype(int)),(0,240,255),2)
        points=np.array(event['positions'],float)
        if len(points):
            for _,x,y in points:cv2.circle(im,(int(x),int(y)),2,(255,100,0),-1)
        x1,y1,x2,y2=map(int,event['hoop']);cv2.rectangle(im,(x1,y1),(x2,y2),(0,200,0),2)
        ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.axis('off')
        score=p.get('card',{}).get('score')
        label=f'Provisional consistency: {score:.1f}/100' if score is not None else 'Pose withheld: ambiguous shooter'
        ax.set_title(f"{event['prediction_id']} | GRU: {event['predicted']}\n{label}",fontsize=10)
    capture.release()
    fig.suptitle('Recorded integration: saved ball tracks (blue), new pose (yellow), hoop (green)\nPose does not change the GRU outcome. Court positions are withheld without confirmed calibration.',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'integration_preview.png',dpi=140);plt.close(fig)
    summary=dict(shooting_outcomes_preserved=verified['reproduced'],shooting_outcomes_changed=0,
        counts=result['summary']['overall'],pose_queries=len(poses['events']),
        pose_scored=sum(p['status']=='scored_provisional_profile' for p in poses['events']),
        pose_withheld=sum(p['status']!='scored_provisional_profile' for p in poses['events']),
        duplicate_import=result['duplicate_import'],
        limitations=['Recorded development smoke test, not new accuracy or real-time performance.',
          'Pose uses annotation-assisted player identity and disjoint provisional reference shots.',
          'Court calibration is not confirmed for this video: no positions or heatmap accuracy claimed.',
          'Only the first six automatic events received pose inference; all 44 shooting events passed through the court event contract.'])
    save(OUT/'report.json',summary)
    print(table.head(6).to_string(index=False));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
