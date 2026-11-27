"""Validate setup before starting inference; all coordinates are native pixels."""
import math
from app.live.regions import ShootingRegions


def validate(settings, media):
    if not isinstance(settings, dict):
        raise ValueError('Analysis settings must be an object.')
    result = dict(settings)
    if result.get('profile_id') is not None and (not isinstance(result['profile_id'], str) or len(result['profile_id']) > 64):
        raise ValueError('Choose a saved reference profile.')
    if result.get('model') not in {'gru', 'cnn'}:
        raise ValueError('Choose Combined GRU or trajectory 1D CNN.')
    for name in ('pose_enabled', 'court_enabled'):
        if type(result.get(name)) is not bool:
            raise ValueError('Choose pose and court options explicitly.')
    if type(result.get('pose_only_fallback', False)) is not bool:
        raise ValueError('Invalid pose-only fallback option.')
    frame = result.get('setup_frame')
    if type(frame) is not int or not 0 <= frame < media['frame_count']:
        raise ValueError('Select a setup frame from the uploaded video.')
    regions = ShootingRegions(True)
    regions.frame_id = frame
    regions.shape = (media['height'], media['width'])
    regions.configure(dict(frame_id=frame, confirmed=True, basket=result.get('basket'), shooting=result.get('shooting')))
    if result['pose_enabled'] or result['court_enabled']:
        if result.get('hand') not in {'left', 'right'}:
            raise ValueError('Choose the selected shooter’s hand.')
        box = result.get('shooter_box')
        if (not isinstance(box, list) or len(box) != 4 or
                any(type(x) not in (float, int) or not math.isfinite(x) for x in box) or
                not 0 <= box[0] < box[2] <= media['width'] or
                not 0 <= box[1] < box[3] <= media['height']):
            raise ValueError('Draw a tight rectangle around the shooter on the setup frame.')
    if result['pose_enabled']:
        from app.live.form import SCORERS, DEFAULT_SCORER, asset_problem
        result['scorer'] = result.get('scorer') or DEFAULT_SCORER
        if result['scorer'] not in SCORERS:
            raise ValueError('Choose a form scorer: ' + ', '.join(SCORERS.values()) + '.')
        problem = asset_problem(result['scorer'])
        if problem:
            raise ValueError(problem)
        for field in ('player', 'camera_setup'):
            if not isinstance(result.get(field), str) or not 1 <= len(result[field].strip()) <= 80:
                raise ValueError('Name the player and fixed camera setup for reference compatibility.')
            result[field] = result[field].strip()
        if result.get('profile_id') and result.get('confirm_compatibility') is not True:
            raise ValueError('Confirm this is the same player, hand and camera setup as the reference.')
    if result['court_enabled']:
        if result.get('calibration_confirmed') is not True:
            raise ValueError('Preview and confirm the four visible paint corners.')
        check_corners(result.get('corners'), media)
    return result


def check_corners(points, media):
    """The court part of the setup on its own: four clicked corners A-B-C-D -> paint calibration.

    Used by Preview paint calibration, so the corners can be checked before the basket, shooting area,
    shooter and player details are filled in. Returns the calibration (its homography maps paint units to pixels).
    """
    from courtvision.backend.contracts import named_calibration
    from courtvision.court_registration_v2.video_tracking import NAMES
    if not isinstance(points, list) or len(points) != 4:
        raise ValueError('Mark four visible paint corners, A–B–C–D.')
    if any(not isinstance(p, list) or len(p) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in p) for p in points):
        raise ValueError('Invalid paint corner coordinates.')
    if any(not 0 <= x < media['width'] or not 0 <= y < media['height'] for x, y in points):
        raise ValueError('Paint corners must be visible inside the image.')
    try:
        return named_calibration({name:dict(x=points[i][0], y=points[i][1], visibility='visible')
                                  for name, i in zip(NAMES, [0, 3, 1, 2])}, None, media['width'], media['height'])
    except ValueError as exc:
        if 'crossed, concave' in str(exc):
            raise ValueError('These corners do not outline the key. Click them in order around it: A baseline corner → B same side at '
                             'the free-throw line → C other end of the free-throw line → D other baseline corner.') from exc
        raise
