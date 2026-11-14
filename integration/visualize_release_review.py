"""Reproduce the calibration/release evidence from saved results, without inference."""
import json
import argparse
import subprocess
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from integration.calibrate_recorded import ROOT, OUT, read, save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--review-video', action='store_true')
    args=parser.parse_args()
    report = read(OUT / 'report.json')
    first_report = report
    reviewed = report['calibration_review']
    poses = read(ROOT / 'outputs/integration_recorded_v1/pose_sidecar.json')
    rows = read(OUT / 'release_frames.json')
    restart_folder = ROOT / 'outputs/integration_court_release_restart_v1'
    if (restart_folder / 'report.json').exists():
        second = read(restart_folder / 'report.json')
        report = dict(report)
        replacement = {r['shot_id']:r for r in second['rows']}
        report['rows'] = [replacement.get(r['shot_id'],r) for r in report['rows']]
        report['associations'] = dict(report['associations'], **second['associations'])
        rows.update(read(restart_folder / 'release_frames.json'))
        report['associated'] = sum(r['identity_status']=='associated_estimate' for r in report['rows'])
        report['mapped'] = sum(r['court_xy'] is not None for r in report['rows'])
        report['segments'] = [dict(calibration_review=r['calibration_review'], processing=r['court_processing'])
                              for r in [first_report, second]]
        report['limitations'].append('One manually confirmed restart; the frame 95-299 gap is not mapped. Track IDs are scoped to their calibration segment.')
    video = ROOT / reviewed['source_video']
    figs = ROOT / 'docs/figures'
    figs.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))

    def frame(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        assert ok, f'Cannot decode frame {f}'
        return im

    def paint(im, xy, title):
        im = cv2.resize(im, (1280, 720))
        points = np.asarray(xy) / 3
        cv2.polylines(im, [np.rint(points[[0, 2, 3, 1]]).astype(np.int32)], True, (0, 230, 255), 2)
        for text, point in zip(['A', 'D', 'B', 'C'], points):
            x, y = np.rint(point).astype(int)
            cv2.drawMarker(im, (x, y), (0, 230, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(im, text, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 230, 255), 2)
        cv2.rectangle(im, (0, 0), (1280, 60), (25, 25, 25), -1)
        cv2.putText(im, title, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.putText(im, 'A-D baseline | B-C free-throw line | paint only, NOT the three-point line',
                    (15, 49), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        return im

    try:
        points = [[p['x'], p['y']] for p in reviewed['points'].values()]
        confirmed = paint(frame(0), points, 'User-confirmed court markings - reference frame 0')
        cv2.imwrite(str(figs / 'integration_confirmed_paint.jpg'), confirmed)
        # The rejected transform is never used as a new calibration. Show the
        # last accepted outline on the next frame as an explicitly unconfirmed guide.
        run = report['court_processing']
        path = OUT / 'backend/sessions' / rows['all_frames_001']['session_id'] / 'runs' / run['run_id'] / 'frames.jsonl'
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        if run['status'] == 'reinitialization_required':
            good = saved[-2]
            failure = paint(frame(run['last_processed_frame']), good['registration']['paint_corners'],
                            f"TRACKING STOP - frame {run['last_processed_frame']}; last accepted outline shown for diagnosis")
            cv2.imwrite(str(figs / 'integration_registration_stop.jpg'), failure)
            # Frame 95 is occluded by the red-shirted player. A later clear
            # frame is a review candidate, NOT an automatic recovery.
            restart_points = (np.array([[179,566],[446,512],[879,582],[872,531]])*3).tolist()
            restart = paint(frame(300), restart_points,
                            'UNCONFIRMED - clearer restart candidate at frame 300 (10 seconds)')
            cv2.imwrite(str(figs / 'integration_recalibration_review.jpg'), restart)
            save(OUT / 'recalibration_draft.json', dict(confirmed=False,
                 reference_frame=300, source_sha256=report['source_sha256'],
                 points=restart_points, reason='Fresh visually proposed points; confirm before a new segment.'))
        if 'segments' in report:
            second_cal = second['calibration_review']
            accepted = paint(frame(second_cal['reference_frame']),
                             [[p['x'],p['y']] for p in second_cal['points'].values()],
                             'USER-CONFIRMED RESTART - frame 300; same physical paint corners')
            cv2.imwrite(str(figs/'integration_confirmed_restart.jpg'),accepted)
        # Exact release estimate plus neighbouring frames: temporal evidence,
        # not a claim that a wrist heuristic identifies the true release exactly.
        fig, axes = plt.subplots(1, 3, figsize=(12, 7))
        p = poses['events'][0]
        for ax, f in zip(axes, [p['release_frame'] - 3, p['release_frame'], p['release_frame'] + 3]):
            im = frame(f)
            crop = im[500:1850, 1050:1750]
            ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); ax.axis('off')
            ax.set_title(f'Frame {f}' + (' - estimated release' if f == p['release_frame'] else ''))
        fig.suptitle('Shot 1: inspect ball departure and the navy-shirted shooter\nFrames shown in time order; release timing still needs visual review')
        fig.tight_layout(); fig.savefig(figs / 'integration_release_timing.png', dpi=140); plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        for ax, p in zip(axes.flat, poses['events']):
            f = p.get('release_frame')
            ambiguous = f is None
            if ambiguous:
                with np.load(ROOT / 'outputs/integration_recorded_v1/pose_keypoints' / (p['shot_id'] + '.npz')) as z:
                    f = json.loads(str(z['quality']))['peak_frame']
            im = frame(f)
            if not ambiguous:
                a = report['associations'][p['shot_id']]
                x1,y1,x2,y2 = map(int, p['shooter_box'])
                cv2.rectangle(im, (x1,y1), (x2,y2), (0,230,255), 7)
                if a['shooter_track_id']:
                    person = next(q for q in rows[p['shot_id']]['players'] if q['association']['id'] == a['shooter_track_id'])
                    x1,y1,x2,y2 = map(int,person['xyxy'])
                    cv2.rectangle(im,(x1,y1),(x2,y2),(255,220,0),5)
            ax.imshow(cv2.cvtColor(cv2.resize(im,(1280,720)),cv2.COLOR_BGR2RGB)); ax.axis('off')
            row = next(r for r in report['rows'] if r['shot_id']==p['shot_id'])
            state = 'Pose shooter ambiguous: no release assigned' if ambiguous else (
                'Matched court player; estimated location' if row['court_track'] else 'Court tracking stopped before this release')
            ax.set_title(f"{p['shot_id']} | frame {f} | unchanged GRU: {row['outcome']}\n{state}", fontsize=10)
        fig.suptitle('Release identity review: yellow = pose-selected box; cyan = matched court box\nPose selection uses annotated player identity. These are model predictions, not outcome ground truth.',fontsize=13)
        fig.tight_layout();fig.savefig(figs/'integration_release_matches.png',dpi=140);plt.close(fig)

        fig, (ax, detail) = plt.subplots(1,2,figsize=(11,6),gridspec_kw={'width_ratios':[1,1.3]})
        ax.plot([0,0,1,1,0],[0,1,1,0,0],color='black')
        ax.text(.5,-.1,'Basket baseline',ha='center');ax.text(.5,1.06,'Free-throw line',ha='center')
        for r in report['rows']:
            if r['court_xy'] is not None:
                u,v=r['court_xy'];ax.scatter(u,v,marker='x' if r['outcome']=='missed' else 'o',s=85)
                ax.annotate('Shot '+str(int(r['shot_id'].rsplit('_',1)[1])),(u,v),xytext=(6,8),textcoords='offset points',fontsize=9)
        ax.set(xlim=(-.3,1.3),ylim=(-.2,1.2),xlabel='Across the paint (unitless)',ylabel='Baseline to free-throw line (unitless)')
        ax.set_title(f"{report['mapped']}/{len(report['rows'])} release positions estimated\nCircle: GRU made | Cross: GRU missed",fontsize=11);ax.grid(alpha=.2)
        detail.axis('off')
        detail.text(0,.93,'What this test establishes',fontsize=16,weight='bold')
        details = ('• Court markings confirmed by Justin.\n\n'
                   f"• {report['associated']}/6 pose-selected shooters linked to court IDs.\n\n"
                   '• Shots 1 and 4 lie just outside paint support.\n\n'
                   '• First segment stops at frame 95. A confirmed\n  restart at 300 completes through frame 1211.\n\n'
                   '• Shot 3 remains ambiguous and unlocalized.\n\n'
                   '• All six GRU outcomes remain unchanged.\n\n'
                   'Development integration check, not accuracy.\nPositions use estimated bbox ground contact.\nNo metres, distances or three-point labels.') if 'segments' in report else (
                   'Court tracking stopped at frame 95.\nLater positions remain unavailable.\nAwaiting confirmed restart; no model changes.')
        detail.text(0,.83,details,fontsize=12,va='top',linespacing=1.4)
        fig.tight_layout();fig.savefig(figs/'integration_release_locations.png',dpi=140);plt.close(fig)
    finally:
        cap.release()
    snapshot = dict(report)
    snapshot['verification'] = {
        name:read(ROOT/f'outputs/integration_recorded_v1/{name}.json')
        for name in ['shooting_verification','shooting_checks','integration_checks','preservation']}
    snapshot['court_processing'] = {k:v for k,v in report['court_processing'].items() if k not in {'created_at','finished_at'}}
    if 'segments' in snapshot:
        snapshot['first_segment_processing'] = snapshot.pop('court_processing')
        snapshot['processed_frames'] = sum(s['processing']['processed_frames'] for s in snapshot['segments'])
        snapshot['accepted_registration_frames'] = sum(s['processing']['registration_accepted_frames'] for s in snapshot['segments'])
        snapshot['unmapped_gap'] = [95,299]
    save(ROOT/'integration/results/court_release_v1.json',snapshot)
    if args.review_video:
        import imageio_ffmpeg
        clip=OUT/'shot_003_shooter_review.mp4'
        if not clip.exists():
            fps=read(ROOT/'outputs/live_development_replay_v1/protocol.json')['source_fps']
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
                '-ss',str(518/fps),'-i',str(video),'-t',str(136/fps),'-vf','scale=1280:-2',
                '-an','-c:v','libx264','-preset','fast','-crf','24','-movflags','+faststart',str(clip)],check=True)
            save(OUT/'shot_003_review_source.json',dict(source_sha256=report['source_sha256'],
                source_frame_interval=[518,653],fps=fps,scope='Full-frame action and ending for shooter review; no inference.'))
    print('Saved calibration, timing, identity and paint-location figures; no model inference.')


if __name__=='__main__':
    main()
