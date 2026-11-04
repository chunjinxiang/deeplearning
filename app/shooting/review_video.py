"""Render an offline review of the verified automatic-window pilot.

Example: python -m app.shooting.review_video --models both
This consumes cached automatic detections/SAM tracks, not arbitrary new videos.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import torch
from courtvision.trajectory_classifier import FrozenTrajectoryScorer, trajectory_input

MODEL_FOLDERS = {
    "prior": ("Own 109 + public 17", "outputs/trackid_trajectory_expansion_v1"),
    "expanded": ("Expanded 525", "outputs/trackid_outdoor_training_v1"),
}


def render_review(root, output, models="both", run_directory=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Preserve the existing review video: {output}")
    selected = list(MODEL_FOLDERS) if models == "both" else [models]
    if any(k not in MODEL_FOLDERS for k in selected):
        raise ValueError("Choose prior, expanded, or both.")
    data = Path(run_directory) if run_directory is not None else root/"data/automatic_gru_pilot_v1"
    cache = Path(run_directory) if run_directory is not None else root/"outputs/automatic_gru_pilot_v1"
    plan = json.loads((data/"plan.json").read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    records = json.loads((data/"records.json").read_text())
    if sha(data/"records.json") != plan["records_sha256"]:
        raise ValueError("Automatic records changed.")
    video = Path(plan["source_video_path"]) if "source_video_path" in plan else root/"videos"/plan["video_id"]
    if sha(video) != plan["source_video_sha256"]:
        raise ValueError("Source video differs from the evaluated clip.")
    for name, expected in plan["protected_checkpoints"].items():
        if sha(root/name) != expected:
            raise ValueError(f"Frozen checkpoint changed: {name}")
    paths, tracks, raw = [], [], []
    for r in records:
        folder = cache/"attempts"/f"{r['index']:04d}"
        done = json.loads((folder/"complete.json").read_text())
        if done["record_sha256"] != hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest():
            raise ValueError("Track cache does not match its automatic window.")
        p = pd.read_csv(folder/"positions.csv")
        np.testing.assert_array_equal(p.frame, np.arange(r["start"], r["end"]+1))
        xy = p[["x", "y"]].to_numpy()
        features = np.zeros((32, 6), dtype=np.float32)
        if r["hoop"] is not None:
            features, _ = trajectory_input(xy, r["start"], r["end"], r["hoop"], plan["fps"])
        raw.append(features);tracks.append(xy);paths.append(folder/"positions.csv")
    raw = np.asarray(raw, dtype=np.float32).reshape(-1, 32, 6)
    expected_input = np.load(cache/"automatic_inputs.npz", allow_pickle=False)["raw"]
    np.testing.assert_array_equal(raw, expected_input)
    reference = pd.read_csv(cache/"predictions.csv")
    torch.set_num_threads(4)
    predictions, timings = {}, {}
    for key in selected:
        title, folder = MODEL_FOLDERS[key]
        start = time.perf_counter();scorer = FrozenTrajectoryScorer(root/folder)
        load_seconds = time.perf_counter()-start
        result = scorer.predict(raw)
        expected = reference[reference.model.eq(title)].set_index("prediction_id").loc[[r["shot_id"] for r in records]]
        if expected.predicted.tolist() != [p["predicted"] for p in result]:
            raise AssertionError("Shared scorer differs from notebook outcomes.")
        np.testing.assert_allclose(expected.made_score.to_numpy(dtype=float), np.array([p["made_score"] for p in result], dtype=float), atol=1e-7, rtol=0, equal_nan=True)
        durations=[]
        for _ in range(5):
            start=time.perf_counter();scorer.predict(raw);durations.append(time.perf_counter()-start)
        timings[key]=dict(load_seconds=load_seconds,median_batch_seconds=float(np.median(durations)),
            attempts=len(raw),repetitions=5,scope="CPU scoring only; inputs cached, models loaded; not total video latency")
        predictions[key]=result
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_name(output.stem+".partial.mp4")
    if temp.exists():
        raise FileExistsError(f"Unfinished render exists: {temp}")
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    fps=plan["fps"];expected_frames=plan["frames"]
    width,height,panel=1280,720,360
    source_width,source_height=json.loads((cache/'base_detection/metadata.json').read_text())['image_size']
    sx,sy=width/source_width,height/source_height
    decoder_log=output.with_suffix('.decode.log');encoder_log=output.with_suffix('.encode.log')
    start=time.perf_counter();count=0
    with decoder_log.open('wb') as dl,encoder_log.open('wb') as el:
        decoder=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-threads','4','-i',str(video),
            '-an','-vf',f'scale={width}:{height}','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE,stderr=dl)
        encoder=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s',f'{width+panel}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264',
            '-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE,stderr=el)
        try:
            while True:
                blob=decoder.stdout.read(width*height*3)
                if not blob:break
                if len(blob)!=width*height*3:raise ValueError('Incomplete decoded frame.')
                frame=np.frombuffer(blob,np.uint8).reshape(height,width,3).copy()
                active=[i for i,r in enumerate(records) if r['start']<=count<=r['end']]
                available=[i for i,r in enumerate(records) if r['end']<=count]
                current=active[0] if active else (available[-1] if available else None)
                def point(x,y):return (int(round(x*sx)),int(round(y*sy)))
                for i in active:
                    r=records[i];xy=tracks[i];local=count-r['start']
                    if r['hoop'] is not None:
                        x1,y1,x2,y2=r['hoop']
                        cv2.rectangle(frame,point(x1,y1),point(x2,y2),(70,210,210),1)
                    for j in range(max(1,local-14),local+1):
                        if np.isfinite(xy[j-1:j+1]).all():
                            cv2.line(frame,point(*xy[j-1]),point(*xy[j]),(220,80,230),2)
                    if np.isfinite(xy[local]).all():
                        cv2.circle(frame,point(*xy[local]),6,(220,80,230),2)
                canvas=np.full((height,width+panel,3),24,np.uint8)
                canvas[:,:width]=frame
                crop=(records[current or 0]['crop'] if records else None) or [0,0,source_width,source_height]
                l,t=point(*crop[:2]);r,b=point(*crop[2:])
                zoom=frame[max(0,t):min(height,b),max(0,l):min(width,r)]
                canvas[:panel,width:]=cv2.resize(zoom,(panel,panel))
                cv2.rectangle(canvas,(0,0),(width-1,58),(20,20,20),-1)
                def text(value,x,y,scale=.55,color=(235,235,235)):
                    cv2.putText(canvas,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                text('CourtVision | Automatic attempts + learned shot outcomes',14,23,.68)
                text(f'OFFLINE REPLAY: SAM can use future frames | {count/fps:6.1f}s | frame {count}',14,47,.52)
                text('Basket zoom | magenta: SAM centre',width+10,382,.48)
                if current is None:
                    text('Waiting for an automatic attempt',width+10,414,.5)
                else:
                    rec=records[current]
                    text(f'Automatic attempt {current+1:02d}',width+10,414,.65)
                    done=count>=rec['end']
                    truncated = rec['proposal_frame']-round(.5*fps)<0 or rec['proposal_frame']+round(3*fps)>=expected_frames
                    status = 'TRUNCATED WINDOW - review needed' if truncated else ('Window complete' if done else 'Tracking - final outcome pending')
                    text(status,width+10,439,.48)
                    for row,key in enumerate(selected):
                        y=474+row*82
                        label='Prior GRU (126 train)' if key=='prior' else 'Expanded GRU (525 train)'
                        text(label,width+10,y,.52)
                        if done:
                            pred=predictions[key][current];outcome=pred['predicted']
                            color=(100,220,130) if outcome=='made' else (100,180,245)
                            text('Predicted '+outcome.upper(),width+10,y+24,.61,color)
                            score=pred['made_score']
                            text('Made score: n/a' if score is None else f'Made score: {score:.3f} (uncalibrated)',width+10,y+44,.43)
                        else:text('Pending',width+10,y+24,.58)
                text(f'Completed automatic attempts: {len(available)}',width+10,654,.48)
                for row,key in enumerate(selected):
                    makes=sum(predictions[key][i]['predicted']=='made' for i in available)
                    misses=sum(predictions[key][i]['predicted']=='missed' for i in available)
                    text(f'{key}: predicted {makes} made / {misses} missed',width+10,677+row*20,.43)
                encoder.stdin.write(canvas.tobytes())
                if count in [int(12*fps),int(30.3*fps),expected_frames-1]:
                    cv2.imwrite(str(output.with_name(f'preview_frame_{count:05d}.jpg')),canvas)
                count+=1
                if count%900==0:print(f'Review render: {count}/{expected_frames} frames',flush=True)
            decoder.stdout.close();encoder.stdin.close()
            if decoder.wait()!=0 or encoder.wait()!=0:raise RuntimeError('Video process failed; inspect decode/encode logs.')
            if count!=expected_frames:raise ValueError(f'Expected {expected_frames} frames, decoded {count}.')
        except BaseException:
            for process in [decoder,encoder]:
                if process.poll() is None:process.kill();process.wait()
            raise
    render_seconds=time.perf_counter()-start
    # Decode the complete encoded output; check its frame count before publishing.
    check=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(temp),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True)
    decoded=[int(line.split('=',1)[1]) for line in check.stdout.splitlines() if line.startswith('frame=')]
    if check.returncode or not decoded or decoded[-1]!=expected_frames:
        raise RuntimeError('Encoded review video failed full-frame validation.')
    temp.replace(output)
    report=dict(video=str(output),source_video_sha256=sha(video),video_sha256=sha(output),
        models=selected,frames=count,fps=fps,duration_seconds=count/fps,encoded_size=[width+panel,height],
        render_seconds=render_seconds,scoring_timings=timings,all_frames_decoded=True,audio='silent review copy',
        input_positions_sha256={str(p):sha(p) for p in paths},
        labels_used_by_renderer=False,predictions_equal_saved_run=True,predictions_equal_notebook=run_directory is None,
        prediction_display='After each complete automatic extraction window; cached SAM itself uses future frames.',
        runtime_note=('See workflow report.json for measured stage timings.' if run_directory is not None else 'Rendering/scoring measured now; prior SAM extraction about 3.6 min. Full-video YOLO timing unavailable. No end-to-end real-time claim.'))
    output.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['video','frames','render_seconds','all_frames_decoded']},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--models',choices=['both','prior','expanded'],default='both')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    target=args.output or args.root/'outputs/automatic_gru_review_v1'/f'practice_review_{args.models}.mp4'
    render_review(args.root,target,args.models)
