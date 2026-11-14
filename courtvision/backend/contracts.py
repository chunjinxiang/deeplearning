"""Versioned JSON contracts and validation independent of HTTP/Pydantic."""
from copy import deepcopy
import base64
import math
import cv2
import numpy as np
from courtvision.court_registration_v2.video_tracking import NAMES, LOCAL, polygon_valid
from courtvision.court_registration_v2.core import fit_homography

VERSION = '1.0'
# Inference-only convention: A -> B -> C -> D follows the paint perimeter.
# A defines the chosen physical baseline corner, not a screen-left assumption.
# Names/LOCAL remain [A, D, B, C]; research annotation orientation stays unchanged.
SESSION_LOCAL_ORIENTATION = dict(kind='session_local', convention='paint_perimeter_v1')
COORDINATES = dict(id='local_paint_unit_v1', units='unitless', physical_dimensions_verified=False,
    origin='paint_baseline.side_0', u_axis='side_0_to_side_1', v_axis='baseline_to_freethrow_at_visible_end',
    paint_corners={k:p.tolist() for k,p in zip(NAMES,LOCAL)},
    mapping_support=dict(u=[-.45,1.45],v=[0.,1.8]),
    warning='Local projective reference, not metres, full-court dimensions, distance or speed.')


class BackendError(ValueError):
    def __init__(self, code, message, *, status=400, details=None):
        super().__init__(message)
        self.code=code;self.status=status;self.details=details or {}

    def response(self):
        return dict(schema_version=VERSION,error=dict(code=self.code,message=str(self),details=self.details))


def integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value<minimum or (maximum is not None and value>maximum):
        raise BackendError('invalid_request',f'{name} must be an integer in the permitted range.')
    return value


def named_calibration(four_points, orientation, width, height):
    if not isinstance(four_points,dict) or set(four_points)!=set(NAMES):
        raise BackendError('invalid_calibration','Supply exactly the four named paint corners.',details={'required_names':NAMES})
    xy=[]
    for name in NAMES:
        point=four_points[name]
        if not isinstance(point,dict) or set(point)!={'x','y','visibility'} or point['visibility']!='visible':
            raise BackendError('invalid_calibration',name+' requires x, y and visibility="visible"; do not infer hidden corners.')
        if any(isinstance(point[k],bool) or not isinstance(point[k],(int,float)) or not math.isfinite(point[k]) for k in ['x','y']):
            raise BackendError('invalid_calibration','Coordinates must be finite native pixel numbers.')
        xy.append([float(point['x']),float(point['y'])])
    if orientation is None:
        orientation=deepcopy(SESSION_LOCAL_ORIENTATION)
    if orientation!=SESSION_LOCAL_ORIENTATION:
        # Backward-compatible reviewed/research orientation; never fabricate anchors.
        required={'visible_end','end_anchor','side_0_anchor','side_1_anchor'}
        if not isinstance(orientation,dict) or set(orientation)!=required or orientation['visible_end'] not in {'end_0','end_1'}:
            raise BackendError('invalid_orientation','Use guided session-local corners, or supply the complete legacy orientation record.')
        if any(not isinstance(orientation[k],str) or not orientation[k].strip() for k in required):
            raise BackendError('invalid_orientation','Legacy orientation descriptions must be nonempty; use guided calibration for a new video.')
        if orientation['side_0_anchor'].strip().casefold()==orientation['side_1_anchor'].strip().casefold():
            raise BackendError('invalid_orientation','The two physical side anchors must differ.')
    pts=np.asarray(xy,np.float64);quad=pts[[0,2,3,1]].astype(np.float32)
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad)<.001*width*height:
        raise BackendError('invalid_calibration','Named corners form a crossed, concave or insufficiently supported quadrilateral.')
    try:
        fit=fit_homography(LOCAL,pts,image_size=(width,height))
        valid,reason=polygon_valid(np.array(fit['H_court_to_image']),LOCAL[[0,2,3,1]],20)
        if not valid:raise ValueError(reason)
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        raise BackendError('invalid_calibration',str(exc)) from exc
    return dict(points=deepcopy(four_points),orientation=deepcopy(orientation),fit=fit,coordinate_system=deepcopy(COORDINATES))


def encoded_image(frame,max_width=None):
    h,w=frame.shape[:2]
    if max_width is not None:
        integer(max_width,'max_width',32,8192)
        dw=min(w,max_width);dh=round(h*dw/w)
        shown=cv2.resize(frame,(dw,dh),interpolation=cv2.INTER_AREA) if dw<w else frame
    else:shown=frame;dw=w;dh=h
    ok,data=cv2.imencode('.jpg',shown,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise BackendError('encoding_failed','Could not encode preview.')
    return dict(mime_type='image/jpeg',base64=base64.b64encode(data).decode('ascii'),width=dw,height=dh,
        original_width=w,original_height=h,
        display_to_original=dict(scale_x=w/dw,scale_y=h/dh,offset_x=0,offset_y=0,
            convention='pixel_centers: native=(display+0.5)*scale-0.5; remove CSS letterbox offsets first'))


# JSON Schema kept small and dependency-free; HTTP also publishes OpenAPI.
FRAME_RESULT_SCHEMA={
    '$schema':'https://json-schema.org/draft/2020-12/schema', 'type':'object',
    'required':['schema_version','frame_index','timestamp_seconds','registration','detection','players','coordinate_system'],
    'properties':{
        'schema_version':{'const':VERSION},'frame_index':{'type':'integer','minimum':0},
        'timestamp_seconds':{'type':'number','minimum':0},
        'registration':{'type':'object','required':['status','valid','H_image_to_local','reasons'],
            'properties':{'status':{'enum':['initialized','accepted','rejected','reinitialization_required']},
                'valid':{'type':'boolean'},'H_image_to_local':{'type':['array','null']},'reasons':{'type':'array'}}},
        'detection':{'type':'object','required':['status','source'],'properties':{'status':{'enum':['available','detector_unavailable','detector_error']},'source':{'type':'string'}}},
        'players':{'type':'array','items':{'type':'object','required':['player_id','confidence','footpoint','court_xy','mapping_status','reasons','uncertainty'],
            'properties':{'player_id':{'type':['string','integer','null']},'confidence':{'type':['number','null']},
                'footpoint':{'type':['array','null']},'court_xy':{'type':['array','null']},
                'mapping_status':{'enum':['mapped','mapped_extrapolated','rejected']},'reasons':{'type':'array'},'uncertainty':{'type':'object'}}}},
        'coordinate_system':{'type':'object','properties':{'id':{'const':'local_paint_unit_v1'},'units':{'const':'unitless'}}}
    }
}

# Structural and state invariants for frontend consumers, including failure frames.
_pair = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}
_matrix = {'type': 'array', 'minItems': 3, 'maxItems': 3,
           'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}}
_nullable_pair = {'anyOf': [_pair, {'type': 'null'}]}
_reg = FRAME_RESULT_SCHEMA['properties']['registration']
_reg['required'] += ['H_local_to_image', 'paint_corners', 'reinitialization_required', 'orientation']
for _key in ['H_image_to_local', 'H_local_to_image']:
    _reg['properties'][_key] = {'anyOf': [_matrix, {'type': 'null'}]}
_reg['properties']['paint_corners'] = {'anyOf': [
    {'type': 'array', 'minItems': 4, 'maxItems': 4, 'items': _pair}, {'type': 'null'}]}
_reg['allOf'] = [{'if': {'properties': {'valid': {'const': False}}},
    'then': {'properties': {'H_image_to_local': {'type': 'null'}, 'H_local_to_image': {'type': 'null'},
                           'paint_corners': {'type': 'null'}, 'reinitialization_required': {'const': True}}},
    'else': {'properties': {'H_image_to_local': _matrix, 'H_local_to_image': _matrix,
                           'reinitialization_required': {'const': False}}}}]
_player = FRAME_RESULT_SCHEMA['properties']['players']['items']
_player['properties']['court_xy'] = _nullable_pair
_player['properties']['footpoint'] = _nullable_pair
_player['properties']['confidence'] = {'anyOf': [{'type': 'number', 'minimum': 0, 'maximum': 1}, {'type': 'null'}]}
_player['allOf'] = [{'if': {'properties': {'mapping_status': {'const': 'rejected'}}},
    'then': {'properties': {'court_xy': {'type': 'null'}}},
    'else': {'properties': {'court_xy': _pair, 'footpoint': _pair, 'confidence': {'type': 'number', 'minimum': .25, 'maximum': 1}}}}]
FRAME_RESULT_SCHEMA['allOf'] = [{
    'if': {'properties': {'registration': {'properties': {'valid': {'const': False}}}}},
    'then': {'properties': {'players': {'items': {'properties': {
        'mapping_status': {'const': 'rejected'}, 'court_xy': {'type': 'null'}
    }}}}}
}]

# Optional additive estimates; legacy raw fields retain their original meaning.
_player['properties']['association'] = {'type':'object',
    'required':['id','status','reliable','score'], 'properties':{
        'id':{'type':['string','null']},'status':{'type':'string'},
        'reliable':{'type':'boolean'},'score':{'type':['number','null']}}}
_player['properties']['position_estimate'] = {'type':'object',
    'required':['court_xy','status','reasons','confidence','measured_floor_contact','extrapolated','trail'],
    'properties':{'court_xy':_nullable_pair,'status':{'enum':['estimated','suppressed','unavailable']},
        'reasons':{'type':'array','items':{'type':'string'}},'measured_floor_contact':{'const':False},
        'extrapolated':{'type':'boolean'},'trail':{'type':'array'}},
    'allOf':[{'if':{'properties':{'status':{'enum':['suppressed','unavailable']}}},
        'then':{'properties':{'court_xy':{'type':'null'},'trail':{'maxItems':0}}},
        'else':{'properties':{'court_xy':_pair}}}]}
_player['allOf'].append({'if':{'properties':{'mapping_status':{'const':'rejected'}}},
    'then':{'properties':{'position_estimate':{'properties':{
        'court_xy':{'type':'null'},'trail':{'maxItems':0}}}}}})

FRAME_RESULT_SCHEMA['properties']['counts']={'type':'object','properties':{
    k:{'type':'integer','minimum':0} for k in ['detector_post_nms','preserved_observations',
        'valid_boxes','mapped','rejected','extrapolated','associated','estimates',
        'contact_suppressed','source_boxes','display_positions','court_markers','outside_display','lost_tracks']}}
FRAME_RESULT_SCHEMA['properties']['counts']['properties']['detector_pre_nms']={'type':'null'}
FRAME_RESULT_SCHEMA['properties']['tracks']={'type':'array','items':{'type':'object',
    'required':['id','label','status','observed','last_observed_frame','seconds_since_observation'],
    'properties':{'id':{'type':['string','null']},'label':{'type':['string','null']},
        'status':{'enum':['tentative','confirmed','lost']},'observed':{'type':'boolean'}}}}
