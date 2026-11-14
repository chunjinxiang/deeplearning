"""Runnable SYNTHETIC integration demo; never attaches to a real-video session.

python -m tools.demo_shot_event_integration --output outputs/my_shot_demo
The output directory must be new. No model loading, downloads or training.
"""
from pathlib import Path
import argparse
import hashlib
import json
import uuid

import cv2
import numpy as np

from courtvision.backend.service import CourtVisionService
from courtvision.backend.contracts import COORDINATES
from courtvision.court_registration_v2.video_tracking import NAMES


def build_demo(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    video=output/'SYNTHETIC_demo.avi'
    image=np.random.default_rng(31).integers(40,210,(240,320,3),dtype=np.uint8)
    # Distinct solid fixture jerseys give the existing appearance matcher stable
    # evidence across MJPEG keyframes; this does not test identity accuracy.
    for (x,y),color in zip([(50,180),(140,120),(210,90),(290,200)],
                           [(40,180,60),(190,70,40),(40,100,210),(150,50,150)]):
        cv2.rectangle(image,(x-10,y-42),(x+10,y+2),color,-1)
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),30.,(320,240))
    if not writer.isOpened():raise RuntimeError('Synthetic fixture encoder unavailable.')
    for _ in range(60):writer.write(image)
    writer.release()
    points={n:dict(x=x,y=y,visibility='visible') for n,(x,y) in zip(NAMES,[(80,65),(240,65),(80,170),(240,170)])}
    service=CourtVisionService(output/'service',shot_data_kind='synthetic_demo')
    try:
        session=service.create_session(video);sid=session['session_id']
        preview=service.preview_calibration(sid,0,points)
        service.confirm_calibration(sid,preview_id=preview['preview_id'],orientation_confirmed=True)
        # Stationary players deliberately exercise the overlap callouts. Random
        # texture is registration detail, not a simulated appearance model.
        boxes={f:[dict(xyxy=[x-8,y-40,x+8,y],confidence=.95)
                   for x,y in [(50,180),(140,120),(210,90),(290,200)]] for f in range(60)}
        run=service.process_video(sid,end_frame=59,external_detections=boxes)
        if run['status']!='completed':raise RuntimeError('Synthetic mapping fixture failed: '+str(run))
        rows=[service.get_frame_results(sid,f) for f in range(60)]
        ids=[p['association']['id'] for p in rows[2]['players']]
        if not all(ids):raise RuntimeError('Synthetic identities failed to initialize.')
        before=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        schedule=[(0,4,'made'),(0,12,'missed'),(0,21,'made'),(1,8,'missed'),(1,16,'made'),(1,35,'missed'),
                  (2,6,'made'),(2,28,'missed'),(2,40,'unknown'),(3,10,'made'),(3,44,'made'),(3,48,'unknown')]
        events=[dict(schema_version='1.1',shot_id=f'synthetic_{i+1:02d}',outcome=outcome,
            outcome_source='synthetic_integration_fixture',release_frame=f,outcome_frame=min(f+5,59),
            shooter_track_id=ids[p],evidence={'synthetic':True,'purpose':'API/chart testing only'})
            for i,(p,f,outcome) in enumerate(schedule)]
        events.append(dict(shot_id='synthetic_unassociated',outcome='made',outcome_source='synthetic_integration_fixture',
                           outcome_frame=55,evidence={'synthetic':True}))
        events.append(dict(shot_id='synthetic_invalid_position',outcome='made',outcome_source='synthetic_integration_fixture',
            release_frame=22,outcome_frame=27,shooter_track_id=ids[1],release_court_xy=[999,999],
            coordinate_system=COORDINATES,evidence={'synthetic':True,'expected':'outcome counted; position withheld'}))
        payload=dict(schema_version='1.1',source_sha256=session['video']['video_sha256'],run_id=run['run_id'],
                     session_id=sid,data_kind='synthetic_demo',events=events)
        first=service.import_shots(sid,payload);retry=service.import_shots(sid,payload)
        assert first['import_result']['added']==14 and retry['import_result']['duplicates']==14
        assert retry['analysis_id']==first['analysis_id']
        manifest=service.render_shot_chart(sid)
        files={f['name']:str(service.shot_artifact_file(sid,manifest['artifact_id'],f['name'])) for f in manifest['files']}
        after=hashlib.sha256(json.dumps([service.get_frame_results(sid,f) for f in range(60)],sort_keys=True).encode()).hexdigest()
        assert before==after
        result=dict(data_kind='synthetic_demo',warning='SYNTHETIC EVENTS — NO REAL MADE/MISSED ACCURACY EVIDENCE',
            summary=service.get_shot_summary(sid),first_import=first['import_result'],duplicate_import=retry['import_result'],
            raw_player_results_unchanged=True,artifacts=files,manifest=manifest)
        for filename,data in [('synthetic_import.json',payload),('demo_result.json',result)]:
            (output/filename).write_text(json.dumps(data,indent=2),encoding='utf-8')
        return result
    finally:service.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs')/('SYNTHETIC_shot_demo_'+uuid.uuid4().hex[:10]))
    args=parser.parse_args();result=build_demo(args.output)
    print(result['warning']);print(json.dumps(result['summary'],indent=2));print(result['artifacts']['shot_chart.png'])


if __name__=='__main__':main()
