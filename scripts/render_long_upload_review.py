"""Render deterministic failure examples from a completed frozen evaluation."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root;out=a.out
    import cv2,imageio_ffmpeg,matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads((out/'report.json').read_text());events=json.loads((out/'events.json').read_text())
    rows=report['per_shot'];ids=sorted({r['label_id'] for r in rows if not r['correct']})
    cap=cv2.VideoCapture(str(root/report['protocol']['source']));fig,axes=plt.subplots(len(ids),8,figsize=(18,3*len(ids)))
    clips=[]
    for axrow,sid in zip(axes,ids):
        records={r['model']:r for r in rows if r['label_id']==sid};r=records['gru']
        event=next(e for e in events['gru'] if e['event_id']==r['event_id'])
        for ax,tick in zip(axrow,np.linspace(round((r['start_seconds']+.3)*30),round((r['end_seconds']+.5)*30),8).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(tick));ok,im=cap.read();assert ok
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.set_xlim(840,2100);ax.set_ylim(1700,180)
            found=[q for q in event['positions'] if q[0]==tick]
            if found:ax.scatter(found[0][1],found[0][2],s=90,facecolors='none',edgecolors='cyan')
            ax.axis('off');ax.set_title(f"#{sid} {tick/30:.2f}s\n{r['actual']} / output {r['predicted']}",fontsize=8)
        start=max(0,r['start_seconds']-.8);end=min(180,r['end_seconds']+1.3);target=out/f'shot_{sid:02d}_full_action.mp4'
        if not target.exists():
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-loglevel','error','-i',str(root/report['protocol']['source']),'-ss',str(start),'-t',str(end-start),'-vf','scale=1280:720','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
        check=cv2.VideoCapture(str(target));duration=check.get(cv2.CAP_PROP_FRAME_COUNT)/check.get(cv2.CAP_PROP_FPS);check.release();assert abs(duration-(end-start))<.1
        clips.append(dict(label_id=sid,actual=r['actual'],gru=records['gru']['predicted'],cnn=records['cnn']['predicted'],
                          path=f'outputs/upload_long_clip_v1/{target.name}',source_start_seconds=start,source_end_seconds=end))
    cap.release();fig.suptitle('All shared errors/abstentions — original reviewed labels retained; cyan = tracked ball',fontsize=14)
    fig.tight_layout();fig.savefig(out/'failure_endings.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(len(ids),2,figsize=(12,3*len(ids)))
    arrays=np.load(out/'model_inputs.npz')
    for axrow,sid in zip(axes,ids):
        r=next(r for r in rows if r['model']=='gru' and r['label_id']==sid);event=next(e for e in events['gru'] if e['event_id']==r['event_id'])
        pts=np.array(event['positions']);h=event['hoop'];w=h[2]-h[0]
        axrow[0].plot((pts[:,1]-(h[0]+h[2])/2)/w,(pts[:,2]-h[1])/w,'.-',ms=3)
        axrow[0].plot([-.5,.5],[0,0],'k-',lw=3);axrow[0].invert_yaxis();axrow[0].set(xlabel='x / hoop width',ylabel='y / hoop width',title=f"#{sid}: reviewed {r['actual']}, output {r['predicted']}")
        raw=arrays[f"gru_{r['event_id']}_raw"];times=arrays[f"gru_{r['event_id']}_frames"]/30
        axrow[1].plot(times,np.where(raw[:,4]>0,raw[:,1],np.nan),'.-')
        axrow[1].axvline(event['anchor_tick']/30,color='orange',linestyle='--',label='anchor')
        axrow[1].invert_yaxis();axrow[1].set(xlabel='Source seconds',ylabel='sampled y / hoop width',title=f"{int(raw[:,4].sum())}/32 observed steps; identical input for CNN/GRU")
    axes[0,1].legend();fig.tight_layout();fig.savefig(out/'failure_tracks.png',dpi=130);plt.close(fig)
    (out/'visual_examples.json').write_text(json.dumps(dict(label_ids=ids,selection='All errors and abstentions from either model; no omitted failed reviewed attempt.',figures=['failure_endings.png','failure_tracks.png'],clips=clips),indent=2))
    print('Rendered failures:',ids,'and',len(clips),'full-action clips.')
if __name__=='__main__':main()
