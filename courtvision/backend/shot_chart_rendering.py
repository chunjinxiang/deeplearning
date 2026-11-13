"""Standalone, display-only shot chart and immutable data artifacts.

Reuses the restored court drawing and local-to-template transform. No video is
decoded and no metric geometry, camera alignment or model is introduced.
"""
import csv
import hashlib
import json
import math
import threading

from .rendering import DISPLAY_TEMPLATE, template_xy
from .shot_events import shot_summary
from courtvision.court_utils import (get_court_settings, draw_court_base, draw_paint_area,
    draw_three_point_line, draw_basket_details, style_court)

ARTIFACT_TYPES = {'shot_chart.png': 'image/png', 'shot_chart.svg': 'image/svg+xml',
    'shot_chart_data.json': 'application/json', 'shot_events_resolved.json': 'application/json',
    'shot_events.csv': 'text/csv', 'shot_summary.json': 'application/json', 'shot_summary.csv': 'text/csv'}
_DRAW_LOCK = threading.Lock()


def chart_data(collection):
    events = collection['events']
    markers = [dict(shot_id=e['shot_id'], event_number=i+1, shooter_track_id=e['shooter_track_id'],
        player_label=e['player_label'], color=e['player_color'], outcome=e['outcome'],
        symbol='hollow_circle' if e['outcome']=='made' else 'cross',
        release_court_xy=e['release_court_xy'], display_xy=template_xy(e['release_court_xy']).tolist(),
        mapping_status=e['mapping_status']) for i,e in enumerate(events)
        if e['release_court_xy'] is not None and e['outcome'] in {'made','missed'}]
    # Connected neighborhoods only affect callouts; every marker keeps its
    # actual resolved location. Nearby events are never jittered or counted once.
    parent=list(range(len(markers)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    cells={}
    for i,m in enumerate(markers):
        x,y=m['display_xy'];cell=(math.floor(x/.45),math.floor(y/.45))
        for dx in [-1,0,1]:
            for dy in [-1,0,1]:
                for j in cells.get((cell[0]+dx,cell[1]+dy),[]):
                    a,b=markers[j]['display_xy']
                    if math.hypot(x-a,y-b)<.45:parent[root(i)]=root(j)
        cells.setdefault(cell,[]).append(i)
    groups={}
    for i,m in enumerate(markers):groups.setdefault(root(i),[]).append(m)
    return dict(schema_version='1.1',analysis_id=collection['analysis_id'],
        source_sha256=collection['source_sha256'],run_id=collection['run_id'],data_kind=collection['data_kind'],
        coordinate_system=collection['coordinate_system'],display_template=DISPLAY_TEMPLATE,
        markers=markers,overlap_groups=[[m['shot_id'] for m in g] for g in groups.values() if len(g)>1],
        overlap_strategy='Markers retain exact locations. Numbered callouts list nearby/coincident events; no jitter. Long groups show a count and continue in the event table.',
        unknown_strategy='Unknown outcomes are reported in the table and totals, not as made/missed markers.',
        unplotted=[dict(shot_id=e['shot_id'],outcome=e['outcome'],reason='unknown_outcome' if e['outcome']=='unknown'
            else '; '.join(e['mapping_reasons'])) for e in events if e['outcome']=='unknown' or e['release_court_xy'] is None])


def _figure(collection,data,summary):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Arc, Rectangle
    from matplotlib.lines import Line2D
    from matplotlib import patheffects
    players=summary['players'];rows=max(1,math.ceil(len(players)/2))
    header=2.2+.64*rows;height=header+8.2+.95
    fig=Figure(figsize=(10.4,height),dpi=180,facecolor='#F5F2ED');FigureCanvasAgg(fig)
    def text(x,top,s,**kwargs):
        return fig.text(x,1-top/height,s,va='center',parse_math=False,**kwargs)
    text(.06,.38,'COURTVISION',fontsize=12,weight='bold',color='#7C5834')
    text(.06,.82,'Shooting summary',fontsize=26,weight='bold',color='#18232B')
    synthetic=collection['data_kind']=='synthetic_demo'
    text(.94,.38,'SYNTHETIC DEMO — NOT INFERENCE' if synthetic else 'MODEL PREDICTIONS',
        fontsize=9,weight='bold',color='#9B3B24' if synthetic else '#52616B',ha='right')
    filename=str(collection.get('filename','Selected recording'))
    text(.94,.83,filename[:64],fontsize=9,color='#52616B',ha='right')
    overall=summary['overall']
    pct=lambda v:'N/A' if v is None else f'{v:.1f}%'
    for x,value,label in zip([.06,.29,.52,.75],
            [overall['made'],overall['missed'],overall['classified_attempts'],pct(overall['shooting_percentage'])],
            ['MADE','MISSED','CLASSIFIED ATTEMPTS','MADE / (MADE + MISSED)']):
        text(x,1.35,str(value),fontsize=22,weight='bold',color='#18232B')
        text(x,1.65,label,fontsize=8,weight='bold',color='#52616B')
    text(.06,1.99,f"Unknown: {overall['unknown']}    •    Unassociated: {overall['unassociated_events']}    •    No position: {overall['unlocalized_events']}    •    Extrapolated: {overall['extrapolated_events']}",
        fontsize=10,color='#38434C')
    for i,p in enumerate(players):
        x=.06+(i%2)*.455;top=2.3+(i//2)*.64
        fig.patches.append(Rectangle((x-.012,1-(top+.39)/height),.435,.56/height,
            transform=fig.transFigure,facecolor='white',edgecolor='#DFD4C5',linewidth=.8))
        text(x,top,p['player_label'],fontsize=12,weight='bold',color=p['player_color'])
        text(x+.405,top,pct(p['shooting_percentage']),ha='right',fontsize=14,weight='bold',color=p['player_color'])
        text(x,top+.25,f"{p['made']} MADE / {p['missed']} MISSED   |   {p['classified_attempts']} classified   |   {p['unknown']} unknown",fontsize=8.8,color='#52616B')
    if not players:
        text(.06,2.43,'No reliably identified shooters — unassociated outcomes remain in the totals.',fontsize=11,color='#52616B')
    ax=fig.add_axes([.07,.95/height,.86,8.2/height])
    court=get_court_settings()
    for draw in (draw_court_base,draw_paint_area,draw_three_point_line,draw_basket_details,style_court):draw(ax,court)
    ax.add_patch(Arc((7.5,5.8),3.6,3.6,theta1=180,theta2=360,color='white',linewidth=1.6,linestyle='dashed'))
    ax.set_title('');ax.set_xlabel('');ax.set_ylabel('')
    for m in data['markers']:
        x,y=m['display_xy']
        options=dict(s=150,linewidths=2.5,zorder=20)
        if m['outcome']=='made':artist=ax.scatter([x],[y],marker='o',facecolors='none',edgecolors=m['color'],**options)
        else:artist=ax.scatter([x],[y],marker='x',c=m['color'],**options)
        artist.set_path_effects([patheffects.Stroke(linewidth=4.7,foreground='#FFF9ED'),patheffects.Normal()])
    annotations=[];byid={m['shot_id']:m for m in data['markers']}
    groups=data['overlap_groups']+[[m['shot_id']] for m in data['markers']
        if not any(m['shot_id'] in group for group in data['overlap_groups'])]
    for i,ids in enumerate(groups):
        first=byid[ids[0]]
        numbers=', '.join(f"{byid[k]['event_number']:02d}" for k in ids[:8])
        if len(ids)>8:numbers+=f' + {len(ids)-8} more'
        caption=numbers+(f'\n{len(ids)} nearby events' if len(ids)>1 else '')
        annotations.append(ax.annotate(caption,first['display_xy'],xytext=(12,14 if i%2==0 else -24),
            textcoords='offset points',fontsize=8,color='#18232B',zorder=30,
            bbox=dict(boxstyle='round,pad=.3',facecolor='#FFF9ED',edgecolor='#B99A72',alpha=.95),
            arrowprops=dict(arrowstyle='-',color='#605348',linewidth=.8)))
    # Move captions, never coordinates, until adjacent caption boxes separate.
    fig.canvas.draw();renderer=fig.canvas.get_renderer();placed=[]
    for annotation in annotations:
        for offset in [14,-28,36,-50,60,-72,84]:
            annotation.set_position((12,offset))
            bounds=annotation.get_window_extent(renderer).expanded(1.05,1.1)
            if not any(bounds.overlaps(old) for old in placed):break
        placed.append(bounds)
    if not data['markers']:
        ax.text(.5,.72,'No localized classified shots',transform=ax.transAxes,ha='center',fontsize=17,
            color='white',weight='bold',bbox=dict(facecolor='#765132',edgecolor='none',alpha=.8,pad=12))
        ax.text(.5,.65,'Statistics and unresolved events are still exported.',transform=ax.transAxes,
            ha='center',fontsize=10,color='white')
    legend=[Line2D([],[],color='#263642',marker='o',markerfacecolor='none',markeredgewidth=2,
        linestyle='None',markersize=9,label='Made'),Line2D([],[],color='#263642',marker='x',
        markeredgewidth=2,linestyle='None',markersize=9,label='Missed')]
    ax.legend(handles=legend,loc='upper right',framealpha=.95,facecolor='#FFF9ED',fontsize=10)
    text(.5,height-.68,'Color identifies the player • Shape identifies the outcome • Numbers identify event-table rows',
        ha='center',fontsize=9,color='#38434C')
    text(.5,height-.43,'Illustrative half-court template • Unitless paint coordinates • Physical dimensions unverified',
        ha='center',fontsize=9,color='#52616B')
    text(.5,height-.2,'Extrapolated positions lie beyond the calibrated paint. Unknown outcomes and overlap details remain in the event table.',
        ha='center',fontsize=8,color='#52616B')
    return fig


def render_shot_artifacts(collection,folder,artifact_id):
    folder.mkdir(parents=True,exist_ok=False)
    data=chart_data(collection);summary=shot_summary(collection['events'])
    summary.update(data_kind=collection['data_kind'],analysis_id=collection['analysis_id'])
    with _DRAW_LOCK:
        figure=_figure(collection,data,summary)
        figure.savefig(folder/'shot_chart.png',dpi=180)
        figure.savefig(folder/'shot_chart.svg',format='svg')
        figure.clear()
    for filename,value in [('shot_chart_data.json',data),('shot_events_resolved.json',collection),('shot_summary.json',summary)]:
        with (folder/filename).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
    fields=['scope','shooter_track_id','player_label','player_color',*summary['overall'].keys()]
    with (folder/'shot_summary.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerow(dict(scope='overall',**summary['overall']))
        for p in summary['players']:writer.writerow(dict(scope='player',**p))
    from .shot_events import FIELDS
    with (folder/'shot_events.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['event_number',*FIELDS]);writer.writeheader()
        for i,e in enumerate(collection['events']):
            writer.writerow(dict(event_number=i+1,**{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in e.items()}))
    manifest=dict(schema_version='1.1',artifact_id=artifact_id,analysis_id=collection['analysis_id'],
        session_id=collection['session_id'],run_id=collection['run_id'],source_sha256=collection['source_sha256'],
        data_kind=collection['data_kind'],status='ready',files=[])
    for name,mime in ARTIFACT_TYPES.items():
        path=folder/name
        manifest['files'].append(dict(name=name,media_type=mime,bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            url=f"/sessions/{collection['session_id']}/shots/artifacts/{artifact_id}/{name}"))
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
    return manifest
