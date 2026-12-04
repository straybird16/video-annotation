"""Source-owned references with deterministic, read-only legacy discovery."""
import hashlib
import json
from pathlib import Path

from video_annotation.common.source_paths import video_key
from .tapnextpp import ROOT, contained_path


def _matches(path, video):
    try:
        value = json.loads(path.read_text())
        return (path.parent / value['source']).resolve() == video
    except (OSError, KeyError, TypeError, ValueError):
        return False


def existing_references(video, kind):
    """Find owner-matched central references at any old or current depth."""
    video = contained_path(video, 'data')
    if kind not in ('points', 'masks'):
        raise ValueError('Reference kind must be points or masks')
    base = ROOT / 'data/reference/rgb'
    pattern = '*.json' if kind == 'points' else 'reference.json'
    result = []
    for path in base.rglob(pattern):
        if any(part.startswith('.') or part in ('alternates', 'legacy', 'history') for part in path.relative_to(base).parts):
            continue
        try:
            value = json.loads(path.read_text())
            if (path.parent / value['source']).resolve() != video:
                continue
            if kind == 'points' and not (value.get('kind') == 'rgb_point_reference' or 'points_xy' in value):
                continue
            if kind == 'masks' and path.name != 'reference.json':
                continue
            result.append(path)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(result)


def collection_root(video, source_root=None):
    """Validate a selected queue root, returning the stable source-space anchor."""
    video = contained_path(video, 'data')
    if source_root is not None:
        selected = contained_path(source_root, 'data')
        if not selected.is_dir() or not video.is_relative_to(selected):
            raise ValueError(f'Source root must be a directory containing {video}: {selected}')
    rgb = (ROOT / 'data/videos/rgb').resolve()
    return rgb if video.is_relative_to(rgb) else (ROOT / 'data').resolve()


def reference_location(video, kind, *, source_root=None, roi_id='1'):
    video = contained_path(video, 'data')
    collection_root(video, source_root)  # Validate only; a queue never owns references.
    base = ROOT / 'data/reference/rgb' / video_key(video)
    if kind == 'points':
        path = base / 'points.csv'
    elif kind == 'masks':
        if not str(roi_id) or Path(str(roi_id)).name != str(roi_id) or str(roi_id) in ('.', '..'):
            raise ValueError('ROI ID must be a single safe path component')
        path = base / 'masks' / str(roi_id) / 'reference.json'
    else:
        raise ValueError('Reference kind must be points or masks')
    return contained_path(path, 'data')


def _mask_identity(value, directory):
    import cv2
    import numpy as np
    path = contained_path(directory / value, 'data')
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError(f'Cannot compare legacy reference mask: {path}')
    foreground = np.ascontiguousarray(pixels != 0)
    return (foreground.shape, hashlib.sha256(foreground.tobytes()).hexdigest())


def reference_signature(path, kind):
    """Compare actual labels/mask pixels, ignoring layout and provenance paths."""
    path = Path(path)
    if kind == 'points':
        from .annotations import read_reference_file
        from .point_categories import normalize_point_labels
        value = read_reference_file(path)
        points = value['points_xy']
        patches = value.get('patches', [{} for _ in points])
        payload = dict(point_ids=value.get('point_ids', list(range(len(points)))),
                       point_labels=normalize_point_labels(value.get('point_labels'), len(points)),
                       point_frames=value.get('point_frames', [value['frame']] * len(points)),
                       points_xy=points, patches=[dict(radius=patch.get('radius', 32),
                           mask=_mask_identity(patch['mask'], path.parent) if patch.get('mask') else None)
                           for patch in patches])
    else:
        value = json.loads(path.read_text())
        prompt = value.get('prompt')
        if prompt is None:
            aliases = {'bbox': 'bbox_xywh', 'polygon': 'polygon_xy', 'circle': 'circle',
                       'mask': 'mask', 'points_xy': 'points_xy', 'point_labels': 'point_labels', 'text': 'text'}
            prompt = {new: value[old] for old, new in aliases.items() if old in value}
            if value.get('schema_version') == 1 and 'mask' in prompt:
                prompt = {'mask': prompt['mask']}
        prompt = dict(prompt)
        prompt.setdefault('object_id', 1)
        if prompt.get('mask'):
            prompt['mask'] = _mask_identity(prompt['mask'], path.parent)
        payload = dict(frame=value['frame'], prompt=prompt)
    payload.update({key: value.get(key) for key in
                    ('width', 'height', 'coordinate_space', 'display_rotation_degrees')})
    return payload


def select_reference(paths, kind, *, canonical=None):
    """Prefer canonical ownership; reject divergent fallback histories."""
    paths = sorted({Path(path) for path in paths})
    if canonical is not None and Path(canonical) in paths:
        return Path(canonical)
    if not paths:
        return None
    signature = reference_signature(paths[0], kind)
    if any(reference_signature(path, kind) != signature for path in paths[1:]):
        locations = ', '.join(str(path) for path in paths)
        raise ValueError(f'Conflicting legacy {kind} references for the same source: {locations}. '
                         'Review or migrate them explicitly before saving a canonical reference.')
    return paths[0]


def ensure_reference_owner(path, video):
    """Never overwrite references belonging to another exact source file."""
    path, video = Path(path), Path(video).resolve()
    metadata = path.with_suffix('.json') if path.suffix == '.csv' else path
    if path.is_symlink() or metadata.is_symlink():
        raise ValueError(f'Reference files must be regular files: {path}')
    if path.exists() and not metadata.is_file():
        raise ValueError(f'Reference metadata is missing: {metadata}')
    if metadata.exists() and not _matches(metadata, video):
        raise ValueError(f'Reference naming collision at {path}; metadata belongs to another source video.')
