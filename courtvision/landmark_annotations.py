"""Versioned landmark datasets and annotation state, independent of inference.

All coordinates refer to the stored image's native pixel grid (top-left origin).
No homography, labels or invisible locations are inferred by this module.
"""
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import uuid

import cv2
import numpy as np

from .video_paths import get_project_root

STATES = ('unlabeled', 'visible', 'not_visible', 'uncertain')
GEOMETRY = ('unverified', 'compatible', 'different')


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else get_project_root()/path).resolve()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_object)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_image(path):
    # Unicode filenames on Windows; do not silently apply EXIF orientation.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def write_png(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'Cannot encode preview: {path}')
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def default_schema():
    from .camera_alignment import canonical_paint
    from .court_utils import get_court_settings
    names = ['left baseline paint corner', 'left free-throw paint corner',
             'right free-throw paint corner', 'right baseline paint corner']
    return dict(schema_version=1, schema_id='courtvision_paint_abcd_v1', coordinate_units='metres',
        image_coordinates='native pixels; origin top-left; x right, y down; no EXIF rotation',
        court_coordinates='CourtVision half court: x across width; baseline y=0',
        geometry_source='courtvision.camera_alignment.canonical_paint / court_utils.get_court_settings',
        court_template=get_court_settings(),
        landmarks=[dict(id=key, name=name, court_xy=[round(float(v),6) for v in xy])
                   for key,name,xy in zip('ABCD',names,canonical_paint())])


def validate_schema(schema):
    if schema.get('schema_version') != 1 or not schema.get('schema_id'):
        raise ValueError('Unsupported landmark definition schema.')
    keys = [r['id'] for r in schema['landmarks']]
    if not keys or len(keys) != len(set(keys)) or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', k) for k in keys):
        raise ValueError('Landmark IDs must be unique stable names, e.g. A, B, hoop_center.')
    for row in schema['landmarks']:
        if not row.get('name') or len(row['court_xy']) != 2 or not np.isfinite(row['court_xy']).all():
            raise ValueError('Each landmark needs a name and finite court-template coordinates.')


def empty_annotation(entry, schema):
    return dict(schema_version=1, image_id=entry['image_id'], image=deepcopy(entry),
        landmark_schema=deepcopy(schema), review_status='draft', updated_at=utc_now(),
        geometry_review='unverified', geometry_note='', notes='',
        landmarks=[dict(id=r['id'], state='unlabeled', xy=None) for r in schema['landmarks']])


def geometry_warnings(document):
    rows = {r['id']:r for r in document['landmarks']}
    visible = [r for r in rows.values() if r['state'] == 'visible']
    issues = []
    for i, a in enumerate(visible):
        for b in visible[i+1:]:
            if np.linalg.norm(np.asarray(a['xy'])-b['xy']) < 1:
                issues.append(f"{a['id']} and {b['id']} occupy the same pixel.")
    if all(k in rows and rows[k]['state'] == 'visible' for k in 'ABCD'):
        points = np.float32([rows[k]['xy'] for k in 'ABCD'])
        if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) < 4:
            issues.append('Visible A/B/C/D must form a non-crossing, nondegenerate paint quadrilateral.')
    return issues


def validate_annotation(document, entry, schema):
    validate_schema(schema)
    if document.get('schema_version') != 1 or document.get('image_id') != entry['image_id']:
        raise ValueError('Annotation image ID/schema mismatch.')
    if document.get('image') != entry or document.get('landmark_schema') != schema:
        raise ValueError('Image provenance or landmark definitions changed; use an explicit dataset migration.')
    if document.get('review_status') not in ('draft','reviewed') or document.get('geometry_review') not in GEOMETRY:
        raise ValueError('Invalid review/geometry status.')
    rows = document.get('landmarks', [])
    expected = [r['id'] for r in schema['landmarks']]
    if len(rows) != len(expected) or [r['id'] for r in rows] != expected:
        raise ValueError('Landmark IDs/order must exactly match the schema; duplicates and missing IDs are rejected.')
    width, height = entry['width'], entry['height']
    for row in rows:
        state, xy = row.get('state'), row.get('xy')
        if state not in STATES:
            raise ValueError('Unknown visibility state.')
        if state in ('unlabeled','not_visible') and xy is not None:
            raise ValueError('Missing/hidden landmarks must have null coordinates, never invented positions.')
        if state == 'visible' and xy is None:
            raise ValueError('Visible landmarks need an observed pixel location.')
        if xy is not None:
            if (not isinstance(xy,list) or len(xy) != 2 or any(type(v) not in (int,float) for v in xy)
                    or not np.isfinite(xy).all() or not 0 <= xy[0] < width or not 0 <= xy[1] < height):
                raise ValueError(f"{row['id']}: coordinates must be within the {width}x{height} original image.")
    if document['review_status'] == 'reviewed':
        if any(r['state'] == 'unlabeled' for r in rows):
            raise ValueError('Assign a visibility state to every landmark before marking reviewed; drafts may be incomplete.')
        if geometry_warnings(document):
            raise ValueError(' '.join(geometry_warnings(document)))


def training_targets(document):
    """Explicit masked normalized targets; this function does not train anything.

    Uncertain/unlabeled points are excluded from coordinate AND visibility loss.
    Known not-visible points supervise visibility only. Geometry remains a
    separate eligibility gate; no nominal FIBA homography is assumed.
    """
    validate_annotation(document, document['image'], document['landmark_schema'])
    reviewed = document['review_status'] == 'reviewed'
    w, h = document['image']['width'], document['image']['height']
    return dict(ids=[r['id'] for r in document['landmarks']],
        xy_normalized=[[r['xy'][0]/w,r['xy'][1]/h] if r['xy'] is not None else [0.,0.] for r in document['landmarks']],
        coordinate_mask=[reviewed and r['state']=='visible' for r in document['landmarks']],
        visibility_target=[int(r['state']=='visible') for r in document['landmarks']],
        visibility_mask=[reviewed and r['state'] in ('visible','not_visible') for r in document['landmarks']],
        geometry_compatible=document['geometry_review']=='compatible')


def preview_image(image, document):
    result = image.copy()
    scale = max(.6, image.shape[1]/1800)
    radius = max(4, round(5*scale))
    for row in document['landmarks']:
        if row['xy'] is None:
            continue
        x,y = map(lambda v:round(v),row['xy'])
        color = (30,220,70) if row['state']=='visible' else (0,180,255)
        cv2.circle(result,(x,y),radius,color,max(2,round(scale*2)))
        label = f"{row['id']} ({row['xy'][0]:.1f}, {row['xy'][1]:.1f}) {row['state']}"
        tw,th = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.55*scale,1)[0]
        origin = (max(0,min(x+8,result.shape[1]-tw-2)), max(th+4,min(y-8,result.shape[0]-4)))
        cv2.putText(result,label,origin,cv2.FONT_HERSHEY_SIMPLEX,.55*scale,(0,0,0),max(3,round(scale*3)),cv2.LINE_AA)
        cv2.putText(result,label,origin,cv2.FONT_HERSHEY_SIMPLEX,.55*scale,color,max(1,round(scale)),cv2.LINE_AA)
    summary = ' | '.join(f"{r['id']}:{r['state']}" for r in document['landmarks'])
    cv2.rectangle(result,(0,0),(result.shape[1],round(32*scale)),(25,25,25),-1)
    cv2.putText(result,summary,(8,round(22*scale)),cv2.FONT_HERSHEY_SIMPLEX,.5*scale,(255,255,255),max(1,round(scale)),cv2.LINE_AA)
    return result


class Dataset:
    def __init__(self, root=None, schema=None):
        self.root = project_path(root or 'data/court_landmarks')
        for folder in ('images','labels','previews','labels/.drafts','labels/.history'):
            (self.root/folder).mkdir(parents=True,exist_ok=True)
        schema_path = self.root/'landmark_schema.json'
        if not schema_path.exists():
            value = schema or default_schema()
            validate_schema(value)
            write_json(schema_path,value)
        self.schema = read_json(schema_path)
        validate_schema(self.schema)
        if schema is not None and schema != self.schema:
            raise ValueError('Dataset already has different landmark definitions.')
        self.manifest_path = self.root/'manifest.json'
        if not self.manifest_path.exists():
            write_json(self.manifest_path,dict(schema_version=1,schema_id=self.schema['schema_id'],images=[]))
        self.manifest = read_json(self.manifest_path)
        if self.manifest.get('schema_version') != 1 or self.manifest.get('schema_id') != self.schema['schema_id']:
            raise ValueError('Manifest schema mismatch.')
        self.entries = self.manifest['images']
        ids = [r['image_id'] for r in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate image IDs in manifest.')
        for entry in self.entries:
            self._id(entry['image_id'])
            self.image_path(entry)

    @staticmethod
    def _id(value):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
            raise ValueError('Unsafe image ID.')
        return value

    def image_path(self, entry):
        path = (self.root/entry['file']).resolve()
        if not path.is_relative_to((self.root/'images').resolve()):
            raise ValueError('Images must be inside the dataset images directory.')
        return path

    def load_image(self, entry):
        path = self.image_path(entry)
        if digest_file(path) != entry['sha256']:
            raise ValueError('Dataset image changed since import; do not reuse its labels.')
        image = read_image(path)
        if image.shape[:2] != (entry['height'],entry['width']):
            raise ValueError('Image resolution mismatch.')
        return image

    def add_image(self, image, source, court_group, *, standard='unknown', label_candidate=None):
        """Write a separate native-pixel PNG. Existing images/labels are never replaced."""
        if not court_group or not source.get('kind'):
            raise ValueError('Source metadata and a leakage-control court/source group are required.')
        if label_candidate is not None and len(label_candidate) != len(self.schema['landmarks']):
            raise ValueError('An imported candidate must supply one location or null per schema ID.')
        pixel_hash = hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest()
        source_key = json.dumps(source,sort_keys=True).encode()
        image_id = 'img_'+hashlib.sha256(source_key+pixel_hash.encode()).hexdigest()[:20]
        existing = next((r for r in self.entries if r['image_id']==image_id),None)
        if existing is not None:
            self.load_image(existing)
            return existing
        path = self.root/'images'/f'{image_id}.png'
        if path.exists():
            if not np.array_equal(read_image(path),image):
                raise ValueError('Refusing to replace an existing dataset image.')
        else:
            write_png(path,image)
        entry = dict(image_id=image_id,file=path.relative_to(self.root).as_posix(),sha256=digest_file(path),
            pixel_sha256=pixel_hash,width=image.shape[1],height=image.shape[0],source=deepcopy(source),
            court_group=court_group,court_standard=standard)
        self.entries.append(entry)
        write_json(self.manifest_path,self.manifest)
        if label_candidate is not None:
            document = empty_annotation(entry,self.schema)
            document['notes'] = 'Imported existing coordinates; recheck identity, visibility, pixel frame and court geometry before review.'
            for row,xy in zip(document['landmarks'],label_candidate):
                row.update(state='visible' if xy is not None else 'unlabeled',xy=xy)
            self.save(entry,document,expected_token=None)
        return entry

    def paths(self, entry):
        key = self._id(entry['image_id'])
        return (self.root/'labels'/f'{key}.json', self.root/'labels/.drafts'/f'{key}.json', self.root/'previews'/f'{key}.png')

    def load(self, entry):
        final,draft,_ = self.paths(entry)
        token = digest_file(final) if final.exists() else None
        # A newer autosaved draft survives a crash; edits never alter original labels.
        path = draft if draft.exists() and (not final.exists() or draft.stat().st_mtime_ns > final.stat().st_mtime_ns) else final
        document = read_json(path) if path.exists() else empty_annotation(entry,self.schema)
        validate_annotation(document,entry,self.schema)
        return document,token

    def draft(self, entry, document):
        validate_annotation(document,entry,self.schema)
        final,draft,_ = self.paths(entry)
        if final.exists():
            saved = read_json(final)
            without_time = lambda value: {k:v for k,v in value.items() if k != 'updated_at'}
            if without_time(saved) == without_time(document):
                draft.unlink(missing_ok=True)
                return
        document['updated_at'] = utc_now()
        write_json(draft,document)

    def save(self, entry, document, expected_token):
        validate_annotation(document,entry,self.schema)
        image = self.load_image(entry)
        final,draft,preview = self.paths(entry)
        actual = digest_file(final) if final.exists() else None
        if actual != expected_token:
            raise ValueError('Annotation changed in another editor. Reopen it before saving; no file was overwritten.')
        if final.exists():
            history = self.root/'labels/.history'/f"{entry['image_id']}_{uuid.uuid4().hex}.json"
            history.write_bytes(final.read_bytes())
        document['updated_at'] = utc_now()
        write_png(preview,preview_image(image,document))
        write_json(final,document)
        draft.unlink(missing_ok=True)
        return digest_file(final)


class AnnotationEditor:
    def __init__(self, dataset, entry):
        self.dataset, self.entry = dataset,entry
        self.document,self.token = dataset.load(entry)
        self.history = []

    def snapshot(self):
        self.history.append(deepcopy(self.document))
        self.history = self.history[-100:]
        self.document['review_status'] = 'draft'

    def set_point(self, key, state, xy=None):
        row = next((r for r in self.document['landmarks'] if r['id']==key),None)
        if row is None:
            raise ValueError('Select an existing landmark ID from the schema.')
        candidate = deepcopy(self.document)
        candidate['review_status'] = 'draft'
        target = next(r for r in candidate['landmarks'] if r['id']==key)
        target.update(state=state,xy=list(xy) if xy is not None else None)
        validate_annotation(candidate,self.entry,self.dataset.schema)
        self.snapshot()
        self.document = candidate
        self.dataset.draft(self.entry,self.document)

    def undo(self):
        if self.history:
            self.document = self.history.pop()
            self.dataset.draft(self.entry,self.document)

    def reset(self):
        self.snapshot()
        self.document['landmarks'] = empty_annotation(self.entry,self.dataset.schema)['landmarks']
        self.dataset.draft(self.entry,self.document)


@dataclass
class Viewport:
    scale: float = 1.
    offset_x: float = 0.
    offset_y: float = 0.

    def fit(self, image_width, image_height, width, height):
        self.scale = min(width/image_width,height/image_height)*.96
        self.offset_x = (width-image_width*self.scale)/2
        self.offset_y = (height-image_height*self.scale)/2

    def to_image(self, x, y):
        return [(x-self.offset_x)/self.scale,(y-self.offset_y)/self.scale]

    def to_screen(self, x, y):
        return [x*self.scale+self.offset_x,y*self.scale+self.offset_y]

    def zoom(self, factor, x, y):
        point = self.to_image(x,y)
        self.scale = max(.01,min(24.,self.scale*factor))
        self.offset_x,self.offset_y = x-point[0]*self.scale,y-point[1]*self.scale


def split_proposal(entries, seed=42):
    """Join court, video, upstream-group and duplicate-image relationships first."""
    parent = list(range(len(entries)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,entry in enumerate(entries):
        source = entry['source']
        tokens = [('court',entry['court_group']),('pixels',entry['pixel_sha256'])]
        tokens += [(key,source[key]) for key in ('video_sha256','upstream_group') if source.get(key)]
        for token in tokens:
            if token in seen:
                parent[find(i)] = find(seen[token])
            seen[token] = i
    groups = {}
    for i,entry in enumerate(entries):
        groups.setdefault(find(i),[]).append(entry['image_id'])
    ordered = sorted(groups.values(),key=lambda ids:hashlib.sha256((str(seed)+min(ids)).encode()).hexdigest())
    result = dict(status='proposal_requires_court_and_provenance_review',seed=seed,groups=[],
        note='Approximate 70/15/15 by groups, never adjacent frames. Existing development images are not untouched test data.')
    count = len(ordered)
    valid_n = max(1,round(count*.15)) if count >= 3 else 0
    test_n = max(1,round(count*.15)) if count >= 3 else 0
    for i,ids in enumerate(ordered):
        split = 'test' if i < test_n else 'validation' if i < test_n+valid_n else 'train'
        result['groups'].append(dict(group_id=f'group_{i:03d}',split=split,image_ids=ids))
    if count < 3:
        result['note'] += ' Fewer than three independent groups: collect more courts before a three-way evaluation.'
    return result
