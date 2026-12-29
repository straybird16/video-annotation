"""Resolve saved, same-pass point and object corrections for comparison overlays."""
from dataclasses import dataclass, replace
import csv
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
class Edit:
    path: Path
    base: Path
    category: str
    point_ids: tuple[int, ...]
    deleted_ids: tuple[int, ...]
    derive_smoothing: bool = False


@dataclass(frozen=True)
class Version:
    name: str
    video: Path
    key: Path
    sources: tuple[Source, ...]
    correction: Path | None = None
    base: Path | None = None
    edits: tuple[Edit, ...] = ()
    box_baselines: tuple[tuple[Path, tuple[int, ...]], ...] = ()

    @property
    def input_paths(self):
        paths = [s.path for s in self.sources] + [p for p, ids in self.box_baselines]
        paths.extend(p for p in (self.base, self.correction) if p is not None)
        for edit in self.edits:
            paths.extend((edit.base, edit.path))
            if _mask_geometry(edit.path):
                paths.extend(p.parents[1]/'metadata.json' for p in (edit.base, edit.path))
        return tuple(dict.fromkeys(paths))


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
    for p in (native/'physical/points.csv', folder/'tapnextpp/points.csv', folder/'bootstapir/points.csv',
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

    # Feature-specific GUI runs can cross models, e.g. physical KLT alongside
    # physical TAPNext++. The first stream claiming a stable ID owns its rows.
    # Keep older grouped exports as fallbacks for IDs the user did not rerun.
    add(folder/'bootstapir/points.csv', 'physical')
    for backend in ('klt', 'klt-affine', 'klt-template', 'tapnextpp'):
        parent = folder/backend
        for pattern in ('points.csv', '*/points.csv', '*/*/points.csv'):
            for path in parent.glob(pattern):
                if any(name.startswith('.') for name in path.relative_to(parent).parts):
                    continue
                if _has(path) and _meta(path).get('model_category'):
                    add(path, 'physical' if backend == 'tapnextpp' else 'planar')
    for path in categorized.glob('sam*/tracks.json'):
        if add(path, 'object_center', objects_only=True):
            covered_masks.update((path.parent/e['masks']).resolve()
                                 for e in _meta(path).get('category_exports', []) if e.get('masks'))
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
    boxes = [folder/'ostrack/tracks.json', *folder.glob('ostrack/guarded-*/tracks.json')]
    for path in sorted(filter(_has, boxes), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        add(path, 'object_center', objects_only=True)
    if any(_meta(s.path).get('model_category') or s.path.parent.name in ('sam21', 'sam31')
           for s in result):
        result = sorted(dict.fromkeys(result), key=lambda s: s.path.stat().st_mtime_ns, reverse=True)
    result.extend(_mask_sources(mask_folder, video, covered_masks))
    return tuple(result)


def _candidate_families(folder, extra_parents=()):
    parents = (folder/'categorized/native/physical', folder/'categorized', folder/'tapnextpp', folder/'bootstapir', *extra_parents)
    for parent in dict.fromkeys(parents):
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir()):
            if not child.is_dir() or child.name.startswith('.') or child.name in ('passes', 'native', 'reference_masks'):
                continue
            # Named saves may be immediate children or one level below corrected.
            # Only explicit provenance below can qualify one as a correction.
            subdirs = sorted(p for p in child.iterdir() if p.is_dir()
                             and not p.name.startswith('.') and p.name not in ('working', 'provisional_export')
                             and 'precheck' not in p.name)
            # A named save below corrected/ can have its own smoothed copy.
            paired = [p/'smoothed' for p in subdirs if (p/'smoothed').is_dir()]
            for version_folder in (child, *subdirs, *paired):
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
        elif m.get('correction_proposal', {}).get('kind') == 'acceleration_jump_guard':
            # A manual edit may have been made on a guarded proposal. Verify
            # every hop, but the guard alone does not constitute a human edit.
            info = m['correction_proposal']
            target, digest = info.get('source_tracks'), info.get('source_tracks_sha256')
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
        metadata_hash = info.get('base_metadata_sha256') or info.get('source_metadata_sha256')
        if metadata_hash:
            side = path.with_suffix('.json')
            if not side.is_file() or _hash(side) != metadata_hash:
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


LATEST = 'latest_corrections/interpolated'
LATEST_SMOOTH = 'latest_corrections/smoothed'


def has_saved_corrections(versions):
    latest = versions.get(LATEST)
    # Include older explicitly saved physical review copies even when no
    # anchors were changed. A generated bbox guard alone does not qualify.
    return bool(latest and latest.edits) or any(k not in ('original',LATEST,LATEST_SMOOTH) for k in versions)


@lru_cache(maxsize=128)
def _public_labels(path, stat):
    # Per-track category is stored on the record, not the collection metadata.
    value = json.loads(path.read_text())
    return {int(t['point_id']):t.get('category','unassigned') for t in value['tracks']}


def _categories(path, fallback):
    meta = _meta(path)
    if fallback == 'object_center' and meta.get('reference_ids'):
        return {int(r['point_id']):'object_center' for r in meta['reference_ids']}
    if 'point_ids' in meta:
        ids = meta['point_ids']
        labels = dict(zip(ids, (v.get('category') for v in meta.get('point_labels', []))))
    else:
        labels = _public_labels(path, _stat(path))
        ids = labels
    return {i:(fallback if labels.get(i) in ('unassigned',None) else labels[i]) for i in ids}


def _attested(meta):
    manual = meta.get('manual_edits', {})
    deleted = set(map(int, manual.get('deleted_point_ids', [])))
    ids = deleted | {int(i) for group in ('anchors','box_anchors')
                     for i, anchors in manual.get(group, {}).items() if anchors}
    qa = meta.get('qa', {})
    ids.update(int(i) for i, entry in qa.get('points', {}).items()
               if entry.get('disposition') != 'excluded')
    ids.update(map(int, qa.get('eligible_ids', [])))
    return ids, deleted


def _latest_edits(candidates, smooth):
    # The source file's actual save time chooses the revision for each semantic
    # identity. A later smoothing pass never changes the precedence of its parent.
    winners = {}
    for path, base, fallback in sorted(candidates, key=lambda v:(_stat(v[0])[1], str(v[0]))):
        meta = _meta(path)
        if not meta.get('manual_edits'):
            continue
        selected, deleted = _attested(meta)
        sibling = smooth.get(path)
        if sibling is not None and _meta(sibling).get('review_version') != 'smoothed':
            # Legacy QA pairs attest every ID. A GUI save also copies untouched
            # tracks, which must not supersede older edits to those IDs.
            selected.update(_categories(path, fallback))
        if not selected:
            continue
        categories = _categories(base, fallback)
        if selected - categories.keys():
            raise ValueError(f'Unknown edited ID in {path}')
        for i in selected:
            category = categories[i]
            if category in ('physical','planar','object_center'):
                winners[category, i] = (path, base, sibling, i in deleted)
    def groups(smoothed):
        result = {}
        for (category, i), (path, base, sibling, deleted) in sorted(winners.items()):
            existing_smooth = smoothed and sibling is not None
            source = sibling if existing_smooth else path
            derive = smoothed and not existing_smooth and category != 'object_center'
            key = (source, base, category, derive)
            ids, deletes = result.setdefault(key, ([], []))
            (deletes if deleted else ids).append(i)
        return tuple(Edit(p,b,c,tuple(ids),tuple(deleted),do_smooth)
                     for (p,b,c,do_smooth),(ids,deleted) in result.items())
    return groups(False), groups(True)


def _mask_geometry(path):
    return path.parent.name == 'geometry' and path.name.startswith('track_') and path.suffix == '.csv'


def _mask_manifests(root):
    for backend in ('sam31','sam21'):
        for roi in sorted((root/backend).glob('roi_*')):
            # Default GUI save: roi/corrected. Named QA: roi/name/{interpolated,smoothed}.
            for target in sorted(roi.iterdir()):
                if not target.is_dir() or target.name.startswith('.') or target.name == 'track':
                    continue
                for manifest in (target/'metadata.json',target/'interpolated/metadata.json',target/'smoothed/metadata.json'):
                    if manifest.is_file():
                        yield manifest


def _mask_meta(geometry, identity):
    m = _meta(geometry.parents[1]/'metadata.json')
    native = geometry.stem.removeprefix('track_')
    ref = m.get('object_references',{}).get(native,{})
    return dict(comparison_geometry=True, source_size_px=m['image_size'],
                source_file_stat=m.get('source_file_stat'), point_ids=[identity],
                query_frame=ref.get('frame',m.get('reference_frame')),
                display_rotation_degrees=m.get('display_rotation_degrees',0))


def _mask_revisions(root, original, issues):
    # ROI-local SAM instance IDs are different from global point IDs, e.g.
    # roi_point_7/geometry/track_8.csv represents dataset point 7.
    revisions, native_ids = {}, None
    for manifest in _mask_manifests(root):
        m = _meta(manifest)
        manual = m.get('manual_correction',{})
        if not manual:
            continue
        out = manifest.parent
        base = (out/manual['base_export']).resolve()
        try:
            if (base.parent.parent.parent != root or base.name != 'track'
                    or not (base/'metadata.json').is_file()
                    or _hash(base/'metadata.json') != manual.get('base_metadata_sha256')):
                raise ValueError('Original mask export differs from the reviewed export.')
            source = _meta(base/'metadata.json')
            if (base/source['source']).resolve() != original.video:
                raise ValueError('Mask correction references another RGB source.')
            if source.get('source_file_stat') and source['source_file_stat'] != list(_stat(original.video)):
                raise ValueError('RGB source signature changed after mask estimation.')
            keyed = {}
            for anchor in manual.get('anchors',[]):
                native = str(anchor['object_id'])
                evidence = (anchor, _hash(out/anchor['mask']) if anchor.get('mask') else None)
                keyed.setdefault(native,[]).append(evidence)
            for interval in manual.get('hidden_intervals',[]):
                keyed.setdefault(str(interval['object_id']),[]).append(interval)
            for native, evidence in keyed.items():
                if not re.fullmatch(r'[a-zA-Z0-9_-]+',native):
                    raise ValueError('Invalid mask instance ID.')
                name = f'track_{native}.csv'
                raw, amended = base/'geometry'/name, out/'geometry'/name
                for geom in (raw,amended):
                    expected = _meta(geom)
                    if (str(expected.get('object_id')) != native or expected.get('csv_sha256') != _hash(geom)
                            or expected.get('native_metadata_sha256') != _hash(geom.parents[1]/'metadata.json')):
                        raise ValueError(f'Mask geometry has a different source or digest: {geom}')
                roi = str(source.get('object_references',{}).get(native,{}).get('roi_id',source['roi_id']))
                point = re.fullmatch(r'point_(\d+)',roi)
                refs = source.get('object_references',{})
                members = ([key for key,r in refs.items() if str(r['roi_id'])==roi]
                           if refs else source.get('object_ids',[]))
                if point and len(members)==1:
                    identity = int(point[1])
                else:
                    if native_ids is None:
                        native_ids = {}
                        for path, meta, cases in _saved_csvs(original):
                            if meta.get('comparison_geometry') and len(cases)==1:
                                native_ids[path] = next(iter(cases))
                            for ref in meta.get('reference_ids',[]):
                                if Path(ref.get('reference_file','')).name == 'reference.json':
                                    native_ids[str(ref['reference_id'])] = ref['point_id']
                    identity = native_ids.get(raw,native_ids.get(roi) if len(members)==1 else None)
                if identity is None:
                    raise ValueError(f'No same-pass dataset ID for SAM ROI {roi}, instance {native}.')
                signature = json.dumps([manual.get('interpolation'),evidence],sort_keys=True)
                family = out.parent if out.name in ('interpolated','smoothed') else out
                revisions.setdefault((raw,identity,family,signature),[]).append(amended)
        except (KeyError,OSError,ValueError) as exc:
            if issues is not None:
                issues.append(dict(video=str(original.video),version=str(out),reason=str(exc)))
    for (base, i, _, _), paths in revisions.items():
        plain = next((p for p in paths if p.parents[1].name=='interpolated'),paths[0])
        smooth = next((p for p in paths if p.parents[1].name=='smoothed'),plain)
        yield Edit(plain,base,'object_center',(i,),()), Edit(smooth,base,'object_center',(i,),())


def _include_masks(plain, smoothed, masks):
    # Each ID wins independently across the mask and box annotation tabs.
    latest = {}
    for interpolated, polished in masks:
        i, = interpolated.point_ids
        old = latest.get(i)
        if old is None or _stat(interpolated.path)[1] > _stat(old[0].path)[1]:
            latest[i] = (interpolated,polished)
    if not latest:
        return plain, smoothed
    for edit in plain:
        if edit.category == 'object_center':
            for i in (*edit.point_ids,*edit.deleted_ids):
                if i in latest and _stat(edit.path)[1] >= _stat(latest[i][0].path)[1]:
                    latest.pop(i)
    def compose(edits, index):
        group = []
        for edit in edits:
            if edit.category == 'object_center':
                ids = tuple(i for i in edit.point_ids if i not in latest)
                deleted = tuple(i for i in edit.deleted_ids if i not in latest)
                if not ids and not deleted:
                    continue
                edit = replace(edit,point_ids=ids,deleted_ids=deleted)
            group.append(edit)
        group.extend(pair[index] for pair in latest.values())
        return tuple(group)
    return compose(plain,0), compose(smoothed,1)


def discover(video, workspace, *, track_dir=None, issues=None):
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
    originals = {s.path for s in sources if s.mask_roi is None}
    public = folder/'categorized/tracks.json'
    if _has(public) and _matches(video, public) and _current_exports(public):
        originals.add(public)
    fallback = {s.path:s.category for s in sources}
    fallback.setdefault(public, 'unassigned')
    candidates, smooth = [], {}
    # Report older fits with different references instead of overlaying a
    # coincident numeric point ID from a separate estimation pass.
    extra_parents = {p.parent for p in originals}
    for backend in ('klt','klt-affine','klt-template'):
        directory = folder/backend
        if directory.is_dir():
            extra_parents.add(directory)
            extra_parents.update(p.parent for p in directory.glob('*/points.csv'))
    seen = set()
    for name, path in _candidate_families(folder, sorted(extra_parents)):
        if path in seen or path in originals:
            continue
        seen.add(path)
        meta = _meta(path)
        if not meta.get('manual_edits') and not meta.get('pose_provenance'):
            continue
        base = _lineage(path, originals, video)
        if base is None:
            if issues is not None and _attested(meta)[0]:
                issues.append(dict(video=str(video), version=str(path.parent.relative_to(folder)),
                                   reason='Correction belongs to another prediction pass or its base hash changed.'))
            continue
        candidates.append((path,base,fallback.get(base)))
        if meta.get('trajectory_smoothing') and meta.get('pose_provenance',{}).get('source_tracks'):
            parent = (path.parent/meta['pose_provenance']['source_tracks']).resolve()
            if parent not in smooth or _stat(path)[1] > _stat(smooth[parent])[1]:
                smooth[parent] = path
        # Preserve existing named physical-only views. Compound views below
        # apply other categories without changing their historical snapshots.
        if fallback.get(base) == 'object_center' or not _review_ids(path,base,fallback.get(base)):
            continue
        if name in result:
            name = path.parent.relative_to(folder).as_posix()
        result[name] = Version(name,video,key,sources,path,base)
    plain, smoothed = _latest_edits(candidates, smooth)
    plain, smoothed = _include_masks(plain, smoothed, _mask_revisions(master.parent/key,result['original'],issues))
    edited_boxes = {}
    for edit in plain:
        if edit.category == 'object_center':
            edited_boxes.setdefault(edit.base,set()).update((*edit.point_ids,*edit.deleted_ids))
    boxes = tuple((base,tuple(sorted(ids))) for base,ids in edited_boxes.items())
    result['original'] = replace(result['original'],box_baselines=boxes)
    if plain or len(result)>1 or any(s.objects_only or s.category == 'object_center' for s in sources):
        for name, edits in ((LATEST,plain),(LATEST_SMOOTH,smoothed)):
            result[name] = Version(name,video,key,sources,edits=edits,box_baselines=boxes)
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
            if master.parent.is_dir():
                for video in sorted(rgb.rglob('*')):
                    if video in found or not video.is_file():
                        continue
                    key = video.relative_to(rgb)
                    mask_root = master.parent/key
                    if (any((mask_root/backend).is_dir() for backend in ('sam21','sam31'))
                            and (not corrected_only or next(_mask_manifests(mask_root),None))):
                        yield video, master/key
        items = folders()
    for video, folder in items:
        try:
            versions = discover(video, workspace, track_dir=folder, issues=issues)
        except (OSError, ValueError, KeyError) as exc:
            if issues is None:
                raise
            issues.append(dict(video=str(video), reason=str(exc)))
            continue
        if versions and (not corrected_only or has_saved_corrections(versions)):
            yield video, versions


def _saved_csvs(version):
    """Yield each original stream with its selected IDs, replacing reviewed physical IDs.

    Metadata describes the entire on-disk CSV; the third item selects the rows
    to draw. Original streams and their metadata are never edited.
    """
    def load(path):
        return _load(version.video,path)

    groups = []
    owner = {}
    roi_ids = {}
    # For a named version its verified base owns overlapping IDs, even if
    # another tracker has since produced a newer estimate for those points.
    sources = version.sources
    if version.correction is not None:
        sources = sorted(sources, key=lambda src: src.path != version.base)
    for src in sources:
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

def _load(video, path):
    from .track_json import materialize_tracks
    from ..common.video import probe_video
    csv_file = path
    if path.suffix == '.json':
        digest = _hash(path)
        cached = path.parent/'.track-json'/f'{path.stem}-{digest[:24]}'/'points.csv'
        csv_file = cached if (_has(cached) and _meta(cached).get('json_source',{}).get('sha256') == digest
                              and _meta(cached).get('tracks_sha256') == _hash(cached)) else materialize_tracks(path)
    meta = _meta(csv_file)
    if not _matches(video,csv_file):
        raise ValueError(f'Video identity differs from {path}')
    if (csv_file.parent/meta['source_video']).resolve() != video:
        geom, _ = probe_video(video)
        if ([geom['width'],geom['height']] != meta.get('source_size_px') or
                geom['source_frames'] != meta.get('query_frame',0) + meta['frames']):
            raise ValueError(f'Moved video geometry or length differs from {path}')
    return csv_file, meta


def _smoothed_points(path, meta, edit, cache_dir):
    from .smoothing import smooth_rows, FIELDS
    from tempfile import NamedTemporaryFile
    keep = set(edit.point_ids)
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = list(dict.fromkeys([*reader.fieldnames,*FIELDS]))
        rows = [row for row in reader if int(row['point_id']) in keep]
    meta = dict(meta, comparison_source=str(edit.path))
    smooth_rows(rows,meta,0.,window_frames=7,max_shift_px=2.)
    with NamedTemporaryFile(mode='w',newline='',prefix='corrected-smoothed-',suffix='.csv',
                            dir=cache_dir,delete=False) as stream:
        target = Path(stream.name)
        writer = csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(rows)
    return target, meta


def source_csvs(version, *, cache_dir=None):
    """Yield render streams and selected IDs, keeping each dataset input immutable.

    Pass the renderer's temporary folder when requesting derived smoothed point
    rows. Without an explicit folder, temporary rows live until iteration ends.
    """
    if cache_dir is None and any(e.derive_smoothing for e in version.edits):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix='comparison-points-') as temp:
            yield from source_csvs(version,cache_dir=temp)
        return
    groups = list(_saved_csvs(version))
    latest = version.name in (LATEST,LATEST_SMOOTH)
    if not latest and not version.box_baselines:
        yield from groups
        return

    def omit(category, ids):
        for _, _, selected in groups:
            for identity in ids:
                if selected.get(identity) == category:
                    selected.pop(identity)

    # Use the original *box* estimate behind manual boxes, including SAM→
    # corrected OSTrack switches. Numeric IDs can also have a point trajectory.
    for base, identities in version.box_baselines:
        omit('object_center',identities)
        if _mask_geometry(base):
            identity, = identities
            path, m = base, _mask_meta(base,identity)
        else:
            path, m = _load(version.video,base)
        groups.append((path,m,dict.fromkeys(identities,'object_center')))
    if latest:
        smooth = version.name == LATEST_SMOOTH
        groups = [(p,dict(m,comparison_bbox_policy=dict(guard=True,smooth=smooth,pinned_frames={}))
                   if 'object_center' in ids.values() else m,ids) for p,m,ids in groups]
        for edit in version.edits:
            omit(edit.category, (*edit.deleted_ids,*edit.point_ids))
            if not edit.point_ids:
                continue
            if _mask_geometry(edit.path):
                identity, = edit.point_ids
                path = edit.path
                m = _mask_meta(path,identity)
                manual = _meta(path.parents[1]/'metadata.json')['manual_correction']
                native = path.stem.removeprefix('track_')
                pins = {int(a['frame']) for a in manual.get('anchors',[]) if str(a['object_id'])==native}
                for interval in manual.get('hidden_intervals',[]):
                    if str(interval['object_id'])==native:
                        pins.update((int(interval['start'])-1,int(interval['end'])))
                m['comparison_bbox_policy'] = dict(guard=False,smooth=smooth and not manual.get('smoothing_radius'),
                                                   pinned_frames={str(identity):sorted(pins)})
                groups.append((path,m,{identity:'object_center'}))
                continue
            path, m = _load(version.video,edit.path)
            if not set(edit.point_ids) <= set(m['point_ids']):
                raise ValueError(f'Edited IDs unavailable in {edit.path}')
            if edit.category == 'object_center':
                manual = m.get('manual_edits') or m.get('qa_anchor_provenance') or {}
                pins = {str(i):sorted({int(row['frame']) for row in manual.get('anchors',{}).get(str(i),[])}
                                      | {int(t) for t in manual.get('box_anchors',{}).get(str(i),{})})
                        for i in edit.point_ids}
                m = dict(m, comparison_bbox_policy=dict(guard=False, pinned_frames=pins,
                    smooth=smooth and not m.get('trajectory_smoothing', {}).get('boxes')))
            elif edit.derive_smoothing:
                path, m = _smoothed_points(path,m,edit,cache_dir)
            groups.append((path,m,dict.fromkeys(edit.point_ids,edit.category)))
    yield from (item for item in groups if item[2])
