"""Apply a recorded human identity review to existing release/court evidence.

This does not rerun models, overwrite the original ambiguous pose result, or
turn a confirmed identity into a confirmed ground-contact position/form score.
Run: python -m integration.review_shooter
"""
from copy import deepcopy
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from courtvision.backend.shots import ShotContext
from courtvision.pose.release import own_shot_release
from integration.calibrate_recorded import ROOT, read, save, digest
from integration.release_matching import match_release
from integration.bridge import join_recorded


def reviewed_association(review, original_pose, context, boxes, frame):
    """Only a confirmed, source/shot-specific review may resolve identity.

    The original pose score status stays unavailable. A separate ready record
    permits identity matching only; all geometric/temporal checks still apply.
    """
    if review.get('confirmed') is not True:
        raise ValueError('Explicit identity confirmation required.')
    if review.get('shot_id') != original_pose.get('shot_id'):
        raise ValueError('Review belongs to another shot.')
    if review.get('source_sha256') != context.video.sha256 or original_pose.get('source_sha256') != context.video.sha256:
        raise ValueError('Review/pose source mismatch.')
    if review.get('selected_pose_track') != 'primary':
        raise ValueError('This review has not verified another cached track.')
    if type(frame) is not int or not context.start_frame <= frame <= context.end_frame or frame not in boxes:
        raise ValueError('Release must be an observed frame in this court segment.')
    assisted = deepcopy(original_pose)
    assisted.update(player=review['confirmed_player'], identity_basis='user_confirmed',
                    release_frame=frame, release_timestamp=frame/context.video.fps,
                    shooter_box=np.asarray(boxes[frame]).tolist(), identity_review=deepcopy(review))
    identity_input = dict(assisted, status='ready')
    association = match_release(identity_input, context, boxes)
    association.update(identity_basis='user_confirmed', reviewer=review['reviewer'],
                       release_basis='unchanged_pose_release_estimator', review_id=review['review_id'])
    # Do not promote the original ambiguous form result or manufacture a score.
    assert assisted['status'] == original_pose['status']
    assert assisted.get('card') == original_pose.get('card')
    return assisted, association


def main():
    review_path = ROOT/'integration/reviews/shot_003_identity_v1.json'
    review = read(review_path)
    for path, wanted in review['input_sha256'].items():
        assert digest(ROOT/path) == wanted, f'Changed reviewed input: {path}'
    model_hashes = read(ROOT/'outputs/integration_recorded_v1/shooting_verification.json')['protected_assets']
    pose_hashes = read(ROOT/'outputs/integration_recorded_v1/preservation.json')['pose_assets_sha256']
    for path, wanted in {**model_hashes, **pose_hashes}.items():
        assert digest(ROOT/path) == wanted, path
    video = ROOT/'videos/practice_session_01_camera_a_first_330s.mov'
    assert digest(video) == review['source_sha256']
    old = read(ROOT/'integration/results/court_release_v1.json')
    source = ROOT/'outputs/integration_recorded_v1'
    selection = read(source/'pose_selection.json')
    query = next(q for q in selection['queries'] if q['shot_uid'] == review['shot_id'])
    original = next(p for p in read(source/'pose_sidecar.json')['events'] if p['shot_id'] == review['shot_id'])
    with np.load(source/'pose_keypoints'/f"{review['shot_id']}.npz", allow_pickle=False) as z:
        frames = z['frame_indices'].copy()
        boxes = {int(f):b.copy() for f,b in zip(frames,z['boxes'])}
        found = own_shot_release(frames,z['times'],z['keypoints'],query['start_frame'],query['end_frame'],
                                 side=selection['hands'][review['confirmed_player']])
        assert found.found, found.reason
        release_frame = int(frames[found.frame])
    rows = {r['frame_index']:r for r in map(json.loads,(ROOT/review['court_frames_path']).read_text().splitlines())}
    row = rows[release_frame]
    assert all(r['source_sha256']==review['source_sha256'] and r['run_id']==row['run_id'] for r in rows.values())
    context = ShotContext(SimpleNamespace(sha256=review['source_sha256'],fps=query['fps']),
                          min(rows),max(rows),lambda f:rows[f],session_id=row['session_id'],run_id=row['run_id'])
    assisted, association = reviewed_association(review,original,context,boxes,release_frame)
    event = next(e for e in read(ROOT/'outputs/live_development_replay_v1/all_frames_events.json') if e['prediction_id']==review['shot_id'])
    joined = join_recorded([event],context,review['source_sha256'],
                          dict(source_sha256=review['source_sha256'],events=[assisted]),
                          release_associations={review['shot_id']:association})
    resolved = joined['events'][0]
    assert resolved['outcome'] == event['predicted'], 'Identity review must not change the outcome.'
    person = next((p for p in row['players'] if p['association']['id']==association['shooter_track_id']),None)
    report = deepcopy(old)
    report['identity_review'] = review
    report['reviewed_event'] = resolved
    report['reviewed_pose_sidecar'] = assisted
    report['reviewed_location_evidence'] = None if person is None else person['position_estimate']
    report['associations'][review['shot_id']] = association
    for r in report['rows']:
        r['identity_basis'] = 'user_confirmed' if r['shot_id']==review['shot_id'] else 'annotation_assisted'
        if r['shot_id'] == review['shot_id']:
            r.update(pose_player=review['confirmed_player'],release_frame=release_frame,
                     identity_status=association['status'],court_track=resolved['shooter_track_id'],
                     mapping_status=resolved['mapping_status'],court_xy=resolved['release_court_xy'],
                     reason=association.get('location_reason',association['reason']))
    report['associated'] = sum(r['court_track'] is not None for r in report['rows'])
    report['mapped'] = sum(r['court_xy'] is not None for r in report['rows'])
    report['before_review'] = dict(associated=old['associated'],mapped=old['mapped'])
    report['limitations'].append('Shot 3 identity confirmed by Justin after full replay. Its original ambiguous pose/form score remains withheld. Identity confirmation does not confirm release timing or floor contact.')
    for before,after in zip(old['rows'],report['rows']):
        assert before['outcome']==after['outcome']
        if before['shot_id'] != review['shot_id']:
            assert all(after[k]==v for k,v in before.items())
    out=ROOT/'outputs/integration_shooter_review_v1';out.mkdir(exist_ok=True)
    # Historical five-match report and all original model outputs stay intact.
    for target in [out/'report.json',ROOT/'integration/results/court_release_v2.json']:
        if target.exists():
            assert read(target)==report, 'Changed review result: use a new version.'
        else:save(target,report)
    pd.DataFrame(report['rows']).to_csv(out/'summary.csv',index=False)
    visualize(report,rows,boxes,video)
    for path, wanted in {**review['input_sha256'], **model_hashes, **pose_hashes}.items():
        assert digest(ROOT/path)==wanted,path
    print(pd.DataFrame(report['rows']).to_string(index=False))
    print(f"Shooters matched: {report['associated']}/6; locations available: {report['mapped']}/6.")
    print('No training, new detection, pose scoring, or model/prediction changes. Original records preserved.')


def visualize(report,court_rows,boxes,video):
    figs=ROOT/'docs/figures';frame=report['reviewed_event']['release_frame']
    cap=cv2.VideoCapture(str(video))
    fig,axes=plt.subplots(1,3,figsize=(15,6))
    try:
        for ax,f in zip(axes,[frame-3,frame,frame+3]):
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
            x1,y1,x2,y2=np.rint(boxes[f]).astype(int)
            cv2.rectangle(im,(x1,y1),(x2,y2),(0,230,255),6)
            pid=report['reviewed_event']['shooter_track_id']
            for p in court_rows[f]['players']:
                if pid is not None and p['association']['id']==pid:
                    x1,y1,x2,y2=np.rint(p['xyxy']).astype(int)
                    cv2.rectangle(im,(x1,y1),(x2,y2),(255,220,0),4)
            ax.imshow(cv2.cvtColor(im[650:1850,800:2100],cv2.COLOR_BGR2RGB));ax.axis('off')
            ax.set_title(f'Frame {f}'+(' - estimated release' if f==frame else ''))
    finally:cap.release()
    fig.suptitle('Shot 3: Justin confirmed the navy-shirted shooter\nYellow: reviewed pose track | Cyan: court track T2 | Position withheld: ground contact uncertain',fontsize=12)
    fig.tight_layout();fig.savefig(figs/'integration_shot3_confirmed.png',dpi=140);plt.close(fig)
    fig,(counts,paint)=plt.subplots(1,2,figsize=(12,5))
    x=np.arange(2);width=.35
    before=[report['before_review']['associated'],report['before_review']['mapped']]
    after=[report['associated'],report['mapped']]
    for delta,values,label,color in [(-width/2,before,'Before review','#9aabc0'),(width/2,after,'After identity confirmation','#2685a6')]:
        bars=counts.bar(x+delta,values,width,label=label,color=color);counts.bar_label(bars,padding=3)
    counts.set_xticks(x,['Shooters matched','Court locations available']);counts.set_ylim(0,7);counts.set_ylabel('Attempts out of six');counts.legend(loc='lower left')
    counts.set_title('Integration coverage, not prediction accuracy')
    paint.plot([0,0,1,1,0],[0,1,1,0,0],color='black')
    for r in report['rows']:
        if r['court_xy'] is not None:
            u,v=r['court_xy'];paint.scatter(u,v,marker='o' if r['outcome']=='made' else 'x',s=65)
            paint.annotate('Shot '+str(int(r['shot_id'].split('_')[-1])),(u,v),xytext=(6,5),textcoords='offset points')
    paint.set(xlim=(-.3,1.3),ylim=(-.2,1.2),xlabel='Across paint (unitless)',ylabel='Baseline to free-throw line (unitless)')
    paint.set_title('Five locations retained; no invented shot 3 point\nCircle: unchanged GRU made | Cross: unchanged GRU missed',fontsize=10)
    paint.text(.5,-.12,'Basket baseline',ha='center');paint.text(.5,1.07,'Free-throw line',ha='center');paint.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figs/'integration_release_review_comparison.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
