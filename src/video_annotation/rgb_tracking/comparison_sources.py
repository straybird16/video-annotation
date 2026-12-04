"""Resolve saved tracking passes and their physical-point edits for comparison overlays."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class Source:
    path: Path
    category: str
    # A native object fallback can only supply IDs absent from higher priority sources.
    objects_only: bool = False
    mask_roi: str | None = None
    mask_object: int | None = None


@dataclass(frozen=True)
class Version:
    name: str
    video: Path
    key: Path
    sources: tuple[Source, ...]
    correction: Path | None = None
    base: Path | None = None


def _stat(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


@lru_cache(maxsize=512)
def _digest(path, signature):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _hash(path):
    return _digest(path, _stat(path))


@lru_cache(maxsize=128)
def _metadata(path, signature):
    if path.name != 'tracks.json':
        return json.loads(path.read_text())
    # Standard collection writers put metadata ahead of the large sample arrays.
    # Stop at its closing brace; opening the picker should not read millions of samples.
    with path.open() as stream:
        prefix = stream.read(16384)
        header = re.match(r'\s*\{.*?"metadata"\s*:\s*', prefix, re.S)
        if header:
            while True:
                try:
                    return json.JSONDecoder().raw_decode(prefix, header.end())[0]
                except json.JSONDecodeError:
                    more = stream.read(max(16384, len(prefix)))
                    if not more:
                        raise
                    prefix += more
    return json.loads(path.read_text())['metadata']


def _meta(path):
    side = path.with_suffix('.json')
    return _metadata(side, _stat(side))


def _has(path):
    return path.is_file() and path.with_suffix('.json').is_file()


def _prefix(video, workspace):
    rgb = workspace/'data/videos/rgb'
    if video.is_relative_to(rgb):
        return video.relative_to(rgb)
    return Path('_data')/video.relative_to(workspace/'data')


def _matches(video, path):
    m = _meta(path)
    recorded = (path.parent/m['source_video']).resolve()
    stat = m.get('source_file_stat')
    if recorded == video:
        return not stat or list(_stat(video)) == stat
    return (not recorded.is_file() and recorded.name == video.name and
            stat == list(_stat(video)))


def _root_sources(folder):
    native = folder/'categorized/native'
    for p in (native/'physical/points.csv', folder/'tapnextpp/points.csv',
              native/'planar/points.csv', folder/'klt-template/adaptive/points.csv',
              folder/'categorized/tracks.json', folder/'ostrack/tracks.json'):
        if _has(p):
            yield p


def _relocated_folder(video, master):
    # An identical basename alone cannot identify an acquisition. Only consider
    # legacy video folders with the saved file signature and an unavailable old path.
    candidates = []
    for folder in master.glob('*/**/'+video.name):
        if folder.is_dir() and any(_matches(video, p) for p in _root_sources(folder)):
            candidates.append(folder)
    return candidates[0] if len(candidates) == 1 else None


def _current_exports(path):
    for entry in _meta(path).get('category_exports', []):
        if entry.get('tracks') and entry.get('sha256'):
            native = (path.parent/entry['tracks']).resolve()
            if not native.is_file() or _hash(native) != entry['sha256']:
                return False
    return True


def _mask_sources(folder, video, covered):
    seen = set()
    for backend in ('sam31','sam21'):
        for manifest in sorted((folder/backend).glob('roi_*/track/metadata.json')):
            if manifest.parent.resolve() in covered:
                continue
            m = _meta(manifest)
            if m.get('kind') != 'rgb_mask_tracks' or (manifest.parent/m['source']).resolve() != video:
                continue
            if m.get('source_file_stat') and m['source_file_stat'] != list(_stat(video)):
                continue
            files = sorted((manifest.parent/'geometry').glob('track_*.csv'))
            for geometry in files:
                token = geometry.stem.removeprefix('track_')
                info = m.get('object_references', {}).get(token, {})
                roi = str(info.get('roi_id', m['roi_id']))
                # For ordinary split SAM3 exports the instance number is local
                # to its ROI. Joint-pass numbering must refer to the same ROI.
                obj = int(token) if token.isdigit() else 0
                count = sum(v.get('roi_id') == roi for v in m.get('object_references', {}).values())
                member = obj if (count > 1 or (not info and len(files) > 1)) else 0
                if (roi, member) not in seen and _has(geometry):
                    seen.add((roi, member))
                    yield Source(geometry, 'object_center', True, roi, member)


def _original_sources(folder, video, mask_folder):
    categorized = folder/'categorized'
    physical = categorized/'native/physical/points.csv'
    planar = categorized/'native/planar/points.csv'
    result = []
    covered_masks = set()

    def add(path, category, objects_only=False):
        if not _has(path) or not _matches(video, path):
            return False
        meta = _meta(path)
        if meta.get('manual_edits') or meta.get('correction_proposal') or meta.get('pose_provenance'):
            return False
        result.append(Source(path, category, objects_only))
        return True

    has_physical = add(physical, 'physical')
    has_planar = add(planar, 'planar')
    composed = categorized/'native/composed/points.csv'
    public = categorized/'tracks.json'
    # Use the package's compact native bbox CSV when it represents this pass.
    # If overwritten, a frozen same-pass original may still hold completed objects.
    for collection in (composed, public, *sorted(categorized.glob('passes/*/original/tracks.json'), reverse=True)):
        if not _has(collection) or not _matches(video, collection) or not _current_exports(collection):
            continue
        entries = _meta(collection).get('category_exports', [])
        if has_planar and has_physical and entries and not any(e.get('masks') for e in entries):
            continue
        add(collection, 'unassigned', objects_only=has_planar and has_physical)
        covered_masks.update((collection.parent/e['masks']).resolve() for e in entries if e.get('masks'))
        break

    if not has_physical:
        add(folder/'tapnextpp/points.csv', 'physical')
    if not has_planar:
        # Prefer the adaptive model if several alternative fits exist for the same queries.
        candidates = [folder/'klt-template/adaptive/points.csv', folder/'klt-template/points.csv',
                      folder/'klt-affine/affine/points.csv', folder/'klt-affine/points.csv',
                      folder/'klt/points.csv', *sorted(folder.glob('klt-template/*/points.csv')),
                      *sorted(folder.glob('klt-affine/*/points.csv'))]
        for path in dict.fromkeys(candidates):
            if add(path, 'planar'):
                break
    if not add(folder/'ostrack/tracks.json', 'object_center', objects_only=True):
        for guarded in sorted(folder.glob('ostrack/guarded-*/tracks.json')):
            if add(guarded, 'object_center', objects_only=True):
                break
    result.extend(_mask_sources(mask_folder, video, covered_masks))
    return tuple(result)


def _candidate_families(folder, extra_parents=()):
    parents = (folder/'categorized/native/physical', folder/'categorized', folder/'tapnextpp', *extra_parents)
    for parent in dict.fromkeys(parents):
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir()):
            if not child.is_dir() or child.name.startswith('.') or child.name in ('passes', 'native', 'reference_masks'):
                continue
            # Named saves may be immediate children or one level below corrected.
            # Only explicit provenance below can qualify one as a correction.
            for version_folder in (child, *sorted(p for p in child.iterdir() if p.is_dir()
                       and not p.name.startswith('.') and p.name not in ('working', 'provisional_export')
                       and 'precheck' not in p.name)):
                if version_folder.name == 'working' or (child.name.startswith('qa_') and
                    version_folder != child and version_folder.name not in ('interpolated', 'smoothed')):
                    continue
                for name in ('tracks.json', 'points.csv'):
                    path = version_folder/name
                    if _has(path):
                        yield version_folder.relative_to(parent).as_posix(), path
                        break


def _lineage(path, originals, video):
    """Find the exact model export through a chain of manual/QA/smoothing saves."""
    visited = set()
    while path not in originals:
        if path in visited or not _has(path) or not _matches(video, path):
            return None
        visited.add(path)
        m = _meta(path)
        if m.get('manual_edits'):
            info = m['manual_edits']
            target, digest = info.get('base_tracks'), info.get('base_tracks_sha256')
        elif m.get('trajectory_smoothing') and m.get('pose_provenance'):
            info = m['pose_provenance']
            target, digest = info.get('source_tracks'), info.get('source_tracks_sha256')
        else:
            return None
        if not target or not digest:
            return None
        path = (path.parent/target).resolve()
        if not path.is_file() or _hash(path) != digest:
            return None
        if info.get('base_metadata_sha256'):
            side = path.with_suffix('.json')
            if not side.is_file() or _hash(side) != info['base_metadata_sha256']:
                return None
    return path


def _review_ids(path, base, fallback):
    """For mixed-category inputs, require a physical edit or explicit physical QA."""
    meta = _meta(base)
    if 'point_ids' in meta:
        ids = meta['point_ids']
        labels = meta.get('point_labels') or [{} for _ in ids]
        physical = {i for i, label in zip(ids, labels)
                    if (fallback if label.get('category','unassigned') == 'unassigned'
                        else label['category']) == 'physical'}
    else:
        from .track_json import load_tracks_json
        records = load_tracks_json(base)['tracks']
        ids = [r['point_id'] for r in records]
        physical = {r['point_id'] for r in records if r.get('category') == 'physical'}
    if len(physical) == len(ids) or not physical:
        return physical
    meta = _meta(path)
    if meta.get('trajectory_smoothing') and meta.get('pose_provenance',{}).get('source_tracks'):
        meta = _meta((path.parent/meta['pose_provenance']['source_tracks']).resolve())
    edits = meta.get('manual_edits', {})
    reviewed = {int(i) for i, anchors in edits.get('anchors', {}).items() if anchors}
    reviewed.update(edits.get('deleted_point_ids', []))
    reviewed.update(int(i) for i in meta.get('qa', {}).get('points', {}))
    return physical & reviewed


def discover(video, workspace, *, track_dir=None):
    """List original and finalized, same-source physical corrections by their saved names."""
    workspace, video = Path(workspace).resolve(), Path(video).resolve()
    if not video.is_file() or not video.is_relative_to(workspace/'data'):
        return {}
    master = workspace/'data/pseudo-ground-truths/point_tracks'
    folder = Path(track_dir).resolve() if track_dir is not None else master/_prefix(video, workspace)
    if not folder.is_dir() and not video.is_relative_to(workspace/'data/videos/rgb'):
        folder = _relocated_folder(video, master) or folder
    key = folder.relative_to(master)
    sources = _original_sources(folder, video, master.parent/key)
    if not sources:
        return {}
    result = {'original': Version('original', video, key, sources)}
    originals = {s.path for s in sources if not s.objects_only}
    public = folder/'categorized/tracks.json'
    if _has(public) and _matches(video, public) and _current_exports(public):
        originals.add(public)
    fallback = {s.path:s.category for s in sources}
    for name, path in _candidate_families(folder, (p.parent for p in sorted(originals))):
        base = _lineage(path, originals, video)
        if base is None or path == base or not _review_ids(path, base, fallback.get(base)):
            continue
        if name in result:
            name = path.parent.relative_to(folder).as_posix()
        result[name] = Version(name, video, key, sources, path, base)
    return result


def inventory(workspace, videos=None, *, corrected_only=False, issues=None):
    """Yield actual video paths and version dictionaries in stable dataset order."""
    workspace = Path(workspace).resolve()
    if videos is not None:
        items = ((Path(v).resolve(), None) for v in videos)
    else:
        master = workspace/'data/pseudo-ground-truths/point_tracks'
        rgb = workspace/'data/videos/rgb'
        def folders():
            moved = None
            found = set()
            for parent, dirs, files in os.walk(master):
                dirs.sort()
                folder = Path(parent)
                if folder.suffix.lower() not in ('.mp4','.mov','.mkv','.avi','.m4v','.webm'):
                    continue
                dirs.clear()
                key = folder.relative_to(master)
                video = (workspace/'data'/Path(*key.parts[1:]) if key.parts[0]=='_data' else rgb/key)
                if video.is_file():
                    found.add(video)
                    yield video, folder
                else:
                    if moved is None:
                        moved = {}
                        for path in (workspace/'data/videos').rglob('*'):
                            if path.is_file() and path.suffix.lower() in ('.mp4','.mov','.mkv','.avi','.m4v','.webm'):
                                moved.setdefault(path.name, []).append(path)
                    matches = [v for v in moved.get(video.name, []) if
                               any(_matches(v,p) for p in _root_sources(folder))]
                    if len(matches) == 1:
                        found.add(matches[0])
                        yield matches[0], folder
                    elif issues is not None:
                        for name, path in _candidate_families(folder):
                            m = _meta(path)
                            if 'interpolation' in m:
                                reason = 'Retimed correction; no original model pass at this frame rate.'
                            elif 'manual_edits' in m or 'pose_provenance' in m:
                                reason = 'Could not uniquely match the recorded RGB source and original model pass.'
                            else:
                                continue
                            issues.append(dict(video=str(video), version=name, reason=reason))
                            break
            if not corrected_only:
                for video in sorted(rgb.rglob('*')):
                    if video in found or not video.is_file():
                        continue
                    key = video.relative_to(rgb)
                    if any((master.parent/key/backend).is_dir() for backend in ('sam21','sam31')):
                        yield video, master/key
        items = folders()
    for video, folder in items:
        try:
            versions = discover(video, workspace, track_dir=folder)
        except (OSError, ValueError, KeyError) as exc:
            if issues is None:
                raise
            issues.append(dict(video=str(video), reason=str(exc)))
            continue
        if versions and (not corrected_only or len(versions)>1):
            yield video, versions


def source_csvs(version):
    """Yield each original stream with its selected IDs, replacing reviewed physical IDs.

    Metadata describes the entire on-disk CSV; the third item selects the rows
    to draw. Original streams and their metadata are never edited.
    """
    from .track_json import materialize_tracks
    from ..common.video import probe_video
    def load(path):
        csv = materialize_tracks(path) if path.suffix.lower() == '.json' else path
        meta = _meta(csv)
        if not _matches(version.video, csv):
            raise ValueError(f'Video identity differs from {path}')
        if (csv.parent/meta['source_video']).resolve() != version.video:
            geom, _ = probe_video(version.video)
            if ([geom['width'],geom['height']] != meta.get('source_size_px') or
                    geom['source_frames'] != meta.get('query_frame',0) + meta['frames']):
                raise ValueError(f'Moved video geometry or length differs from {path}')
        return csv, meta

    groups = []
    owner = {}
    roi_ids = {}
    for src in version.sources:
        if src.mask_roi is not None:
            m = _meta(src.path.parents[1]/'metadata.json')
            roi = src.mask_roi
            point = re.fullmatch('point_([0-9]+)', roi)
            if point:
                identity = int(point.group(1))
                if identity in owner:
                    continue
            else:
                if src.mask_object == 0 and roi in roi_ids:
                    continue
                identity = int(roi) if roi.isdigit() else 0
                while identity in owner:
                    identity += 1
            categories = {identity: 'object_center'}
            owner[identity] = (src, categories)
            fields = dict(comparison_geometry=True, source_size_px=m['image_size'],
                          source_file_stat=m.get('source_file_stat'), point_ids=[identity],
                          display_rotation_degrees=m.get('display_rotation_degrees',0))
            groups.append((src.path, fields, categories))
            continue
        csv, m = load(src.path)
        for ref in m.get('reference_ids', []):
            if Path(ref.get('reference_file','')).name == 'reference.json':
                roi_ids[str(ref['reference_id'])] = ref['point_id']
        ids = m['point_ids']
        labels = m.get('point_labels') or [{}]*len(ids)
        if len(labels) != len(ids):
            raise ValueError(f'Misaligned per-point labels in {src.path}')
        categories = {}
        for identity, label in zip(ids, labels):
            category = label.get('category', 'unassigned')
            if category == 'unassigned':
                category = src.category
            if identity not in owner and (not src.objects_only or category == 'object_center'):
                categories[identity] = category
                owner[identity] = (src, categories)
        if categories:
            groups.append((csv, m, categories))
    if version.correction is not None:
        csv, m = load(version.correction)
        if version.base is None:
            raise ValueError('Correction has no verified model export')
        base_meta = load(version.base)[1]
        base_ids = set(base_meta['point_ids'])
        base_frames = dict(zip(base_meta['point_ids'], base_meta.get('query_frames',
                               [base_meta['query_frame']]*len(base_ids))))
        edit_frames = m.get('query_frames', [m['query_frame']]*len(m['point_ids']))
        if any(base_frames.get(i) != frame for i, frame in zip(m['point_ids'], edit_frames)):
            raise ValueError(f'Corrected track IDs or query frames differ from {version.base}')
        fallback = next((s.category for s in version.sources if s.path == version.base),None)
        reviewed = _review_ids(version.correction, version.base, fallback)
        # A saved combined collection can share IDs with other runs. Reuse a
        # native owner only when the collection explicitly cites that same file.
        native_base = {(version.base.parent/e['tracks']).resolve(): set(e.get('point_ids', []))
                       for e in _meta(version.base).get('category_exports', [])
                       if e.get('tracks') and e.get('sha256') and
                       _hash((version.base.parent/e['tracks']).resolve()) == e['sha256']}
        deleted = set(_meta(version.correction).get('manual_edits', {}).get('deleted_point_ids', []))
        smoothing = _meta(version.correction).get('pose_provenance', {})
        if smoothing.get('source_tracks'):
            previous = (version.correction.parent/smoothing['source_tracks']).resolve()
            deleted.update(_meta(previous).get('manual_edits', {}).get('deleted_point_ids', []))
        replaced = {}
        if (set(m['point_ids']) | deleted) - base_ids:
            raise ValueError(f'Unknown corrected point IDs in {version.correction}')
        for identity in (set(m['point_ids']) | deleted) & reviewed:
            entry = owner.get(identity)
            if entry is None:
                continue
            src, categories = entry
            same_pass = (src.path == version.base or identity in native_base.get(src.path, ()))
            # The native composed CSV is the writer's source for its public JSON.
            if (not same_pass and version.base.name == 'tracks.json'
                    and src.path == version.base.parent/'native/composed/points.csv'):
                same_pass = any(identity in native_base.get((src.path.parent/e['tracks']).resolve(), ())
                                for e in _meta(src.path).get('category_exports', []) if e.get('tracks'))
            if categories[identity] == 'physical' and same_pass:
                if identity not in deleted:
                    replaced[identity] = categories[identity]
                del categories[identity]
        if replaced:
            groups.append((csv, m, replaced))
    yield from (g for g in groups if g[2])
