"""Observable stage counts; no inference about people missed by the detector."""

def display_position(player, result, *, raw=False):
    if not result['registration']['valid'] or player['court_xy'] is None:
        return None
    estimate=player.get('position_estimate',{})
    if not raw and estimate.get('status')=='suppressed':
        return None
    return player['court_xy'] if raw else (estimate.get('court_xy') or player['court_xy'])


def frame_counts(result, *, raw=False):
    # Use the same cached display transform as rendering. The lazy import
    # avoids initialization cycles; drawing bounds never change raw mappings.
    from .rendering import court_template
    players=result['players']
    positions=[xy for p in players if (xy:=display_position(p,result,raw=raw)) is not None]
    template=court_template()
    visible=sum(0<=q[0]<540 and 0<=q[1]<540 for q in map(template.point,positions))
    return dict(detector_post_nms=len(players),preserved_observations=len(players),
        detector_pre_nms=None, # detector API does not expose those proposals
        valid_boxes=sum(p['xyxy'] is not None for p in players),
        mapped=sum(p['court_xy'] is not None for p in players),
        rejected=sum(p['court_xy'] is None for p in players),
        extrapolated=sum(p['mapping_status']=='mapped_extrapolated' for p in players),
        associated=sum(p.get('association',{}).get('reliable',False) for p in players),
        estimates=sum(p.get('position_estimate',{}).get('court_xy') is not None for p in players),
        contact_suppressed=sum(p.get('position_estimate',{}).get('status')=='suppressed' for p in players),
        source_boxes=sum(p['xyxy'] is not None for p in players),
        display_positions=len(positions),court_markers=int(visible),
        outside_display=len(positions)-int(visible),
        lost_tracks=sum(t['status']=='lost' for t in result.get('tracks',[])))
