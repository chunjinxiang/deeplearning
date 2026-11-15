"""Replay retained actual detections; separately test labelled synthetic distractors."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.live.regions import ShootingRegions
from app.live.service import DashboardLiveService
from courtvision.core import Detection


def main():
    before=json.loads((ROOT/'outputs/live_shooter_matching_v2/protected_before.json').read_text())
    rows=json.loads((ROOT/'outputs/live_shooter_matching_v2/final_gru_checked/capture.json').read_text())['rows']
    def selection(shooting):
        r=ShootingRegions(True);r.observe(np.zeros((720,1280,3),np.uint8));r.configure(dict(frame_id=1,basket=[410,230,505,320],shooting=shooting,confirmed=True));return r
    regions=selection([100,80,950,700]);full=selection([0,0,1280,720]);raw=[];filtered=[];totals={k:0 for k in ['ball','hoop','player']};injected_removed=0;full_frame_changed=0
    for row in rows:
        ds=[Detection(d['label'],d['conf'],tuple(d['xyxy'])) for d in row['detections']];out=regions.filter(ds)
        raw.append(ds);filtered.append(out)
        for k,v in regions.rejected.items():totals[k]+=v
        # A selected basket may remove duplicate hoops even with a full-image shooting area.
        full_frame_changed+=int(sorted(full.filter(ds),key=repr)!=sorted(ds,key=repr))
        synthetic=[Detection('ball',.99,(1100,100,1120,120)),Detection('hoop',.99,(1050,200,1120,260)),Detection('player',.99,(1080,300,1250,690))]
        clean=list(out);dirty=regions.filter(ds+synthetic);assert dirty==clean;injected_removed+=len(synthetic)
    models,Session=DashboardLiveService('cpu')._load();comparisons=[]
    for model in ['gru','cnn']:
        base=Session(models,1280,model);area=Session(models,1280,model);dirty=Session(models,1280,model);same=True
        for row,ds,fs in zip(rows,raw,filtered):
            a=base.update_detections(ds,row['time']);b=area.update_detections(fs,row['time']);c=dirty.update_detections(regions.filter(ds+[Detection('ball',.99,(1100,100,1120,120)),Detection('hoop',.99,(1050,200,1120,260))]),row['time'])
            assert b==c
            same=same and a['events']==b['events'] and a['pending']==b['pending']
        a=base.finish();b=area.finish();c=dirty.finish();assert b==c
        comparisons.append(dict(model=model,baseline=a['counts'],selected=b['counts'],same_events_all_frames=same and a['events']==b['events'],pending_after_stop=b['pending'],selected_events=b['events']))
    assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in before.items())
    report=dict(frames=len(rows),basket=regions.basket,shooting=regions.shooting,actual_rejected=totals,synthetic_rejected=injected_removed,synthetic_filtered_stream_identical=True,full_frame_changed_frames=full_frame_changed,comparisons=comparisons,protected_files=len(before),protected_unchanged=True,
      limits='Retained detections from the practice sample, not independent miniature-hoop accuracy. Synthetic distractors are deliberately outside the selected area. False detections inside it remain possible; no new outcome labels or retraining.')
    folder=ROOT/'outputs/live_regions_v1';folder.mkdir(exist_ok=True)
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(ROOT/'integration/results/live_regions_v1.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
