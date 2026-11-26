"""24 Nov rehearsal audit: plot each reviewed attempt's hoop-relative ball track around the anchor."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/live_rehearsal_20261124_v1'
b=json.loads((OUT/'baseline.json').read_text())
fig,axs=plt.subplots(3,6,figsize=(19,11),layout='constrained')
makes={2,3,4,7,10,11,15,16}
for i,(ax,e) in enumerate(zip(axs.flat,b['events']),1):
 c=next(c for c in b['cases'] if c['event_id']==e['event_id']);p=np.array(c['positions']);h=c['hoop'];w=h[2]-h[0];cx=(h[0]+h[2])/2;t=c['anchor'];sel=(p[:,0]>=t-12)&(p[:,0]<=t+25);p=p[sel]
 x=(p[:,1]-cx)/w;y=(p[:,2]-h[1])/w
 ax.plot(x,y,color='lightgrey');ax.scatter(x,y,c=(p[:,0]-t)/30,cmap='coolwarm',vmin=-.4,vmax=.8,s=18)
 if len(p):ax.annotate('start',(x[0],y[0]),fontsize=7)
 ax.plot([-.5,.5],[0,0],'k-',lw=3);ax.axvline(0,color='grey',ls=':',lw=.5)
 ax.set_ylim(3,-2);ax.set_xlim(-3,3);ax.set_aspect('equal');ax.grid(alpha=.2)
 actual='Confirmed MADE' if i in makes else 'Outcome uncertain' if i in {6,12} else 'Confirmed MISSED'
 pred=e['predictions']['cnn'];ax.set_title(f"Shot {i}: {pred['predicted']}\n"+actual,fontsize=10)
 ax.set_xlabel('Ball x / hoop width');ax.set_ylabel('Ball y / hoop width')
axs.flat[-1].axis('off')
fig.suptitle('Actual tracked positions near the basket (blue = earlier, red = later)\nBlack bar = detected hoop top; gaps are joined for display only',fontsize=15)
fig.savefig(OUT/'trajectory_audit.png',dpi=130);plt.close(fig)

# Consecutive real frames around the contact, not OpenCV VFR random seeking.
for shot in [1,2,5,6,10,12,15,16,17]:
 e=b['events'][shot-1];tm=e['anchor_tick']/30+10.5
 times=[tm-.3+j*.1 for j in range(12)]
 fig,axs=plt.subplots(2,6,figsize=(15,7),layout='constrained')
 for ax,sec in zip(axs.flat,times):
  im=plt.imread(OUT/'frames'/f'{round(sec*10)+1:05d}.jpg')
  ax.imshow(im);ax.set_xlim(330,540);ax.set_ylim(580,285);ax.axis('off');ax.set_title(f'{sec:.1f} s')
 fig.suptitle(f'Shot {shot}: consecutive 0.1-second screen frames near basket (time alignment approximate)')
 fig.savefig(OUT/f'contact_{shot:02d}.png',dpi=110);plt.close(fig)
