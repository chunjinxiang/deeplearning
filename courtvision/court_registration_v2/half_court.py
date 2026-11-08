"""Half-court views over the unchanged general v2 physical feature schema.

Filtering never declares a feature absent. Side correction is a lossless ID
permutation, not a pixel transform; callers must obtain human confirmation.
"""
from copy import deepcopy
from pathlib import Path
import uuid
import numpy as np
from .core import FEATURES, template, digest, write_json, calibrate, point_line_residuals

MODES = {'single_basket': 'Single Basket / Half-Court', 'full_court': 'Full schema (advanced)'}
LAYOUTS = ('unknown', 'physical_half_court', 'full_court')
GROUPS = ('Points', 'Lines', 'Arcs', 'Optional Context')
STATE_HELP = {
    'unannotated': 'Not labeled or unnecessary for this task. No visibility claim.',
    'visible': 'You can identify this exact physical feature and its pixels.',
    'occluded': 'The expected feature is covered by a player/object. No guessed pixels.',
    'out_of_frame': 'The feature lies outside this image, not necessarily outside the venue.',
    'not_visible': 'Cannot see the feature; the reason is unknown. No guessed pixels.',
    'uncertain': 'Its identity or location is doubtful. Approximate pixels are optional; excluded from fitting.',
    'not_applicable': 'The physical feature does not exist at this venue. Requires an explicit reason; not a negative visibility label.',
}
ORIENTATION_HELP = (
    'Before clicking: identify the physical basket end and two fixed sides of the venue. '
    'Use a wall, building or other permanent anchor. Screen left/right and camera near/far '
    'are descriptions of this image only: never rename IDs when the camera moves. '
    'Selecting a basket filters the list; it does not confirm orientation or erase the other end. '
    'Leave orientation unconfirmed if unsure. A one-basket view does not prove a one-basket venue.'
)

def view_settings(doc):
    """Old schema-v2 documents need no migration; default GUI view is half court."""
    end=doc.get('orientation',{}).get('visible_end')
    return doc.get('view',dict(mode='single_basket',selected_end=end if end in ('end_0','end_1') else 'end_0'))

def validate_scope(doc):
    view=view_settings(doc)
    if view.get('mode') not in MODES or view.get('selected_end') not in ('end_0','end_1'):
        raise ValueError('Invalid annotation view / selected physical basket end.')
    venue=doc.get('venue',{'layout':'unknown'})
    if venue.get('layout') not in LAYOUTS:raise ValueError('Invalid physical venue layout.')
    if venue['layout']!='unknown' and not venue.get('evidence','').strip():
        raise ValueError('Record how the physical venue layout is known; a cropped video is insufficient.')
    # In a confirmed full court neither basket is physically nonexistent.
    if venue['layout']=='full_court':
        for key,f in doc.get('features',{}).items():
            if key.endswith(('.hoop_center','.backboard_outline')) and f['state']=='not_applicable':
                raise ValueError('A full court has another basket: use out_of_frame / not_visible, or revise venue evidence.')

def feature_groups(mode='single_basket', selected_end='end_0'):
    if mode not in MODES or selected_end not in ('end_0','end_1'):raise ValueError('Invalid view.')
    groups={g:[] for g in GROUPS}
    for key,feature in FEATURES.items():
        if mode=='single_basket' and not (key.startswith(selected_end+'.') or key.startswith('sideline.')):continue
        group=('Optional Context' if not feature['planar'] else 'Points' if feature['kind']=='point'
               else 'Arcs' if feature['kind']=='polyline' else 'Lines')
        groups[group].append(key)
    return groups

def feature_help(key):
    role=key.split('.')[1] if key.startswith('end_') else key.split('.')[0]
    descriptions={
        'paint_baseline':'Where the outer lane boundary meets the inner baseline edge, at the basket end of the paint.',
        'paint_freethrow':'Where the outer lane boundary meets the far edge of the free-throw line. Label only an observable intersection, not a hidden extension.',
        'boundary_corner':'Where the basketball baseline and sideline inner edges meet. Do not use another sport\'s rectangle.',
        'threepoint_junction':'Where the straight corner three-point stripe changes into the curved arc, on its outer edge. Do not use a free-throw semicircle.',
        'lane':'Trace a visible section of the outer lane boundary between the baseline and free-throw line.',
        'threepoint_straight':'Trace the outer edge of the straight three-point marking beside the basket, before it joins the arc.',
        'baseline':'Trace the inner edge of the basketball endline under the selected basket.',
        'freethrow':'Trace the visible free-throw stripe edge farther from the basket baseline.',
        'threepoint_arc':'Trace visible samples along the OUTER three-point arc. The smaller free-throw semicircle is a different marking.',
        'sideline':'Trace the inner edge of the basketball court\'s side boundary, on this fixed venue side.',
        'centerline':'Full-court centerline (axis), or its sideline intersection when a side suffix is present.',
        'center_circle':'Outer edge of the center circle; not the free-throw semicircle.',
        'hoop_center':'Optional visible rim center, above the floor. Never a planar homography correspondence.',
        'backboard_outline':'Optional visible backboard outline, above the floor. Never a planar homography correspondence.',
    }
    side=key.split('.')[-1]
    return descriptions[role]+(f' Use the permanent {side} anchor, not screen position.' if side.startswith('side_') else '')

def side_swap_candidate(doc, *, end_0_anchor, side_0_anchor):
    """Simultaneously exchange ALL side-qualified records without losing a slot.

    A one-way move into an occupied ID is deliberately not supported. Even if
    both sides contain labels this permutation retains both whole records.
    Every affected label and orientation must be reviewed again.
    """
    if not end_0_anchor.strip() or not side_0_anchor.strip():raise ValueError('Describe the proposed physical anchors before swapping.')
    candidate=deepcopy(doc)
    for key in FEATURES:
        if key.endswith(('.side_0','.side_1')):
            other=key[:-1]+('1' if key.endswith('0') else '0')
            candidate['features'][key]=deepcopy(doc['features'][other])
            candidate['features'][key]['confirmed']=False
    candidate['orientation'].update(end_0_anchor=end_0_anchor.strip(),side_0_anchor=side_0_anchor.strip(),confirmed=False)
    candidate['review_status']='draft'
    from .core import validate
    validate(candidate)
    return candidate

def backup_before_correction(doc, files, destination):
    """Byte-exact backups plus unsaved GUI state, to a new unique directory."""
    folder=Path(destination)/('side_correction_'+uuid.uuid4().hex)
    folder.mkdir(parents=True,exist_ok=False)
    records=[]
    for p in map(Path,files):
        if not p.exists():continue
        target=folder/p.parent.name/p.name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as output:output.write(p.read_bytes())
        records.append(dict(source=str(p),backup=str(target),sha256=digest(p)))
    write_json(folder/'unsaved_document.json',doc)
    write_json(folder/'backup_manifest.json',dict(files=records,reason='Human-requested simultaneous side-ID swap; originals retained.'))
    return folder

def half_court_template(base, selected_end='end_0'):
    """Selected-end VIEW of a verified definition, retaining canonical x/y.

    The midpoint crop is a template display extent, never a surveyed venue
    boundary or a claim that a physically single-basket venue has that depth.
    Unknown dimensions produce no metric points or projection.
    """
    if selected_end not in ('end_0','end_1'):raise ValueError('Select a physical basket end.')
    if base!=template(base['template_id'],dimensions=base.get('dimensions_m'),evidence=base.get('evidence')):
        raise ValueError('Invalid parent template definition.')
    view=deepcopy(base)
    view['scope']=dict(mode='single_basket',selected_end=selected_end,extent_kind='reference_view_only_not_venue_boundary')
    view['points']={k:v for k,v in base['points'].items() if k.startswith(selected_end+'.')}
    view['curves']={k:v for k,v in base['curves'].items() if k.startswith(selected_end+'.')}
    if base['dimensions_m']:
        length=base['dimensions_m']['length'];width=base['dimensions_m']['width']
        y0,y1=(0.,length/2) if selected_end=='end_0' else (length/2,length)
        for side,x in [('side_0',0.),('side_1',width)]:view['curves'][f'sideline.{side}']=[[x,y0],[x,y1]]
    return view

def calibrate_half_court(doc, base, selected_end='end_0', *, threshold_px=4., max_line_error_px=12.):
    """Review/dimension guards + selected-end fit + whole-view horizon check."""
    from .core import validate
    validate(doc,check_image=True)
    scope=view_settings(doc)
    if scope['selected_end']!=selected_end:raise ValueError('Selected end differs from the annotation view.')
    if doc['orientation']['visible_end'] not in (selected_end,'both'):
        raise ValueError('Setup required: confirm which physical basket is visible.')
    view=half_court_template(base,selected_end)
    if not base['dimensions_verified'] or doc['court']['dimensions_status']!='verified':
        raise ValueError('Setup required: verify this venue\'s physical dimensions; no metric half-court is assumed.')
    if not np.isfinite(max_line_error_px) or max_line_error_px<=0:
        raise ValueError('Line-check tolerance must be finite positive native pixels.')
    selected=deepcopy(doc)
    for key,f in selected['features'].items():
        if key not in view['points'] and FEATURES[key]['kind']=='point':
            f.update(state='unannotated',pixels=[],confirmed=False)
    result=calibrate(selected,base,threshold_px=threshold_px)
    support=np.asarray([p for curve in view['curves'].values() for p in curve],float)
    poles=np.c_[support,np.ones(len(support))]@np.asarray(result['H_court_to_image'])[2]
    if not np.isfinite(poles).all() or np.min(abs(poles))<1e-8 or poles.min()*poles.max()<=0:
        raise ValueError('Invalid half-court projection: horizon crosses the displayed reference area.')
    checks=point_line_residuals(doc,view,result)
    bad=[k for k,v in checks.items() if v['max_px']>max_line_error_px]
    if bad:raise ValueError('Half-court projection disagrees with separately confirmed lines: '+', '.join(bad))
    result.update(scope=view['scope'],separate_line_checks=checks,max_line_error_px=max_line_error_px)
    return result,view
