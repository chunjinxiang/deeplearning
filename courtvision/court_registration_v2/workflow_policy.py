"""Project-scope exclusions, including derivatives referenced by older manifests.

These checks change workflow eligibility, never the stored image or annotation.
Keep source recording identity/hashes in derivatives so exclusions survive renaming.
"""
from .core import DATA, read_json

POLICY_PATH = DATA / 'workflow_policy.json'


def _name(value):
    return str(value or '').replace('\\', '/').rsplit('/', 1)[-1].casefold()


def exclusion_reason(entry):
    """Accept an image entry, annotation, registry group, or frozen learning row."""
    if 'image' in entry and isinstance(entry['image'], dict):
        entry = entry['image']
    if entry.get('status') == 'excluded_by_user' or entry.get('split') == 'excluded_by_user':
        return entry.get('exclusion_reason', 'Excluded by user')
    if not POLICY_PATH.exists():
        return None
    source = entry.get('source') or {}
    names = {_name(entry.get(k)) for k in ('recording_id', 'path', 'image_path', 'source_path')}
    names.update(_name(source.get(k)) for k in ('video', 'path'))
    hashes = {entry.get(k) for k in ('sha256', 'image_sha256', 'source_sha256')}
    hashes.add(source.get('video_sha256'))
    ids = {entry.get(k) for k in ('image_id', 'derived_from_image_id')}
    court = entry.get('court_id', entry.get('court_group', entry.get('court_group_id')))
    for rule in read_json(POLICY_PATH).get('exclusions', []):
        if rule.get('status') != 'excluded_by_user':
            continue
        known_names = {_name(v) for v in rule.get('recording_ids', []) + rule.get('image_paths', [])}
        known_hashes = set(rule.get('video_sha256', []) + rule.get('image_sha256', []))
        known_ids = rule.get('image_ids', [])
        derivative = any(i and (i == k or i.startswith(k + '_')) for i in ids for k in known_ids)
        if ((names - {''}) & known_names or (hashes - {None}) & known_hashes
                or court in rule.get('court_group_ids', []) or derivative):
            return rule['reason']
    return None


def require_active(entry, operation):
    reason = exclusion_reason(entry)
    if reason:
        raise ValueError(f'{operation} blocked: excluded_by_user — {reason}')


def annotation_entries(manifest):
    """Filter archived manifests too; an all-excluded worklist gives a clear error."""
    entries = [e for e in manifest.get('images', []) if not exclusion_reason(e)]
    if not entries:
        reason = manifest.get('exclusion_reason') or next(
            (exclusion_reason(e) for e in manifest.get('images', []) if exclusion_reason(e)), None)
        if reason:
            raise ValueError('No active annotation images: excluded_by_user — ' + reason)
        raise ValueError('No active annotation images in this worklist.')
    return entries
