"""One public, timestamped JSON collection with legacy CSV reader adapters.

Track identity/reference metadata live once per track; samples are typed arrays
described by that track's columns. Binary SAM masks remain native data-local NPZ
files, referenced by source frame and native object ID. Materialized CSV files
are disposable compatibility views, never the public source of truth.
"""
from copy import deepcopy
import csv
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4

import numpy as np

from video_annotation.common.validation import require_no_output_references
from video_annotation.common.video import probe_video
from .tapnextpp import contained_path, write_json

KIND = 'rgb_track_collection'
SCHEMA_VERSION = 1
_PER_TRACK = ('point_ids', 'query_frames', 'query_points_xy', 'query_patches', 'point_labels')
_REPEATED = {'point_id', 'category', 'backend'}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_track_json(path):
    """Distinguish a collection from legacy points.json metadata sidecars."""
    path = Path(path)
    if path.suffix.lower() != '.json' or not path.is_file():
        return False
    try:
        value = json.loads(path.read_text())
        return isinstance(value, dict) and value.get('kind') == KIND
    except (OSError, ValueError):
        return False


def _path(value, base):
    return contained_path(Path(base)/value, 'data')


def _relative(value, old, new):
    return os.path.relpath(_path(value, old), new)


def _rebase_metadata(metadata, old, new):
    value = deepcopy(metadata)
    for key in ('source_video', 'quality_file', 'source_metadata'):
        if value.get(key):
            value[key] = _relative(value[key], old, new)
    for patch in value.get('query_patches', []):
        if patch.get('mask'):
            patch['mask'] = _relative(patch['mask'], old, new)
    for native in value.get('category_exports', []):
        for key in ('tracks', 'masks'):
            if native.get(key):
                native[key] = _relative(native[key], old, new)
    for entry in value.get('reference_ids', []):
        if entry.get('reference_file'):
            entry['reference_file'] = _relative(entry['reference_file'], old, new)
    proposal = value.get('correction_proposal')
    if proposal:
        for key in ('source_tracks', 'source_metadata'):
            if proposal.get(key):
                proposal[key] = _relative(proposal[key], old, new)
    manual = value.get('manual_edits')
    if manual and manual.get('base_tracks'):
        manual['base_tracks'] = _relative(manual['base_tracks'], old, new)
    source = value.get('json_source')
    if source and source.get('path'):
        source['path'] = _relative(source['path'], old, new)
    pose = value.get('pose_provenance')
    if pose:
        for key in ('source_tracks', 'source_metadata'):
            if pose.get(key):
                pose[key] = _relative(pose[key], old, new)
    return value


def _json_value(value, field):
    if value in ('', None):
        return None
    if field == 'mask' and isinstance(value, str):
        value = json.loads(value)
    elif isinstance(value, str):
        if re.fullmatch(r'[+-]?\d+', value):
            return int(value)
        try:
            number = float(value)
        except ValueError:
            return value
        if not math.isfinite(number):
            raise ValueError(f'Track field {field} is not finite')
        return number
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'Track field {field} is not finite')
    return value


def _timestamps(video, metadata):
    try:
        _, pts = probe_video(video, timing=True)
        if pts is None or not len(pts) or not np.isfinite(pts).all():
            raise ValueError('Source presentation timestamps are unavailable')
        return pts, dict(timestamp_method='source presentation timestamps, origin at first presented frame',
                         timestamp_units='microseconds', timestamps_inferred=False)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        fps = metadata.get('source_metadata_fps')
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('No source PTS or valid source metadata FPS for track timestamps') from exc
        return None, dict(timestamp_method='nominal source frame / source_metadata_fps; PTS unavailable',
                          timestamp_units='microseconds', timestamps_inferred=True,
                          timestamp_warning=str(exc))


def _mask_sources(value, metadata, base):
    sources = value if value is not None else metadata.get('category_exports', [])
    out = {}
    for item in sources:
        if isinstance(item, tuple):
            identity, _, folder = item
            item = dict(point_id=identity, masks=str(folder))
        if not isinstance(item, dict) or not item.get('masks'):
            continue
        folder = _path(item['masks'], base)
        native = json.loads((folder/'metadata.json').read_text())
        format = native.get('native_format') or ('sam2' if native.get('backend') == 'sam21' else 'sam3')
        if format not in ('sam2', 'sam3'):
            raise ValueError('Unknown native mask format')
        ids = native.get('object_ids', [])
        identity = item.get('object_id', ids[0] if len(ids) == 1 else None)
        if identity is None:
            raise ValueError('A native mask export with several objects needs object_id')
        if ids and identity not in ids:
            raise ValueError('Requested mask object ID is absent from native metadata')
        out[int(item['point_id'])] = dict(folder=folder, format=format, object_id=int(identity),
                                         roi_id=native.get('roi_id'))
    return out


def _mask_reference(source, frame, output_parent):
    path = source['folder']/f'{frame:06d}.npz'
    if not path.is_file():
        return None
    result = dict(path=os.path.relpath(path, output_parent), format=source['format'],
                  object_id=source['object_id'])
    if source['format'] == 'sam2':
        result['roi_id'] = source['roi_id']
    return result


def _export_manual_base(metadata, csv_parent, json_parent):
    manual = metadata.get('manual_edits')
    if not manual:
        return
    base = _path(manual['base_tracks'], csv_parent)
    if base.suffix.lower() != '.csv' or not base.with_suffix('.json').is_file():
        return
    sidecar = json.loads(base.with_suffix('.json').read_text())
    source = sidecar.get('json_source')
    if source:
        canonical = _path(source['path'], base.parent)
        digest = _digest(canonical)
        if source['sha256'] != digest:
            raise ValueError('Original JSON tracks changed since their compatibility view was created')
        manual.update(base_tracks=os.path.relpath(canonical, json_parent),
                      base_tracks_sha256=digest, base_metadata_sha256=digest, base_format=KIND)


def export_tracks_json(csv_path, output_json, *, mask_sources=None, destination=None):
    """Compose a legacy CSV+metadata export into the public JSON contract.

    mask_sources optionally supplies ``{point_id, masks:<native export folder>,
    object_id?}`` entries; otherwise category_exports metadata supplies them.
    Existing per-sample mask references survive correction/re-export unchanged.
    destination optionally supplies the final logical JSON location when the
    actual output is staged for an atomic master-folder publication.
    """
    csv_path = contained_path(csv_path, 'data')
    target = contained_path(output_json, 'data')
    output = contained_path(destination, 'data') if destination is not None else target
    if csv_path.suffix.lower() != '.csv' or output.suffix.lower() != '.json':
        raise ValueError('Track collection export needs an input CSV and output JSON')
    if target == csv_path.with_suffix('.json'):
        raise ValueError('Choose a JSON filename separate from the original CSV metadata sidecar')
    original = json.loads(csv_path.with_suffix('.json').read_text())
    video = _path(original['source_video'], csv_path.parent)
    pts, timing = _timestamps(video, original)
    native_masks = _mask_sources(mask_sources, original, csv_path.parent)
    metadata = _rebase_metadata(original, csv_path.parent, output.parent)
    # Rewrite materialization-only manual provenance before its rebased path is
    # confused with a public dependency. Ordinary original CSVs remain supported.
    if original.get('manual_edits'):
        bridge = deepcopy(original)
        _export_manual_base(bridge, csv_path.parent, output.parent)
        if bridge['manual_edits'].get('base_format') == KIND:
            metadata['manual_edits'] = bridge['manual_edits']
    metadata.pop('json_source', None)
    pose = original.get('pose_provenance')
    if pose and pose.get('source_tracks'):
        base = _path(pose['source_tracks'], csv_path.parent)
        if base.suffix.lower() == '.csv' and base.with_suffix('.json').is_file():
            marker = json.loads(base.with_suffix('.json').read_text()).get('json_source')
            if marker:
                canonical = _path(marker['path'], base.parent)
                digest = _digest(canonical)
                if digest != marker['sha256']:
                    raise ValueError('Source JSON pose provenance changed')
                metadata['pose_provenance'].update(source_tracks=os.path.relpath(canonical, output.parent),
                    source_tracks_sha256=digest, source_tracks_format=KIND)
                if pose.get('source_metadata'):
                    metadata['pose_provenance'].update(source_metadata=os.path.relpath(canonical, output.parent),
                                                      source_metadata_sha256=digest)
    metadata.pop('tracks_sha256', None)
    metadata.pop('tracks_bytes', None)
    metadata.update(tracks=output.name, **timing)
    ids = original['point_ids']
    starts = original.get('query_frames', [original['query_frame']]*len(ids))
    labels = original.get('point_labels', [{} for _ in ids])
    patches = metadata.get('query_patches', [{} for _ in ids])
    tracks = {}
    for index, identity in enumerate(ids):
        label = labels[index]
        tracks[identity] = dict(point_id=identity, category=label.get('category', 'unassigned'),
            properties=label.get('properties', []), backend=None,
            reference=dict(frame=starts[index], point_xy=original['query_points_xy'][index], patch=patches[index]),
            columns=[], samples=[])
        if label.get('preferred_tracker') is not None:
            tracks[identity]['preferred_tracker'] = label['preferred_tracker']
    with csv_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        columns = [field for field in reader.fieldnames if field not in _REPEATED and field != 'timestamp_us']
        columns.insert(columns.index('frame')+1, 'timestamp_us')
        for track in tracks.values():
            track['columns'] = list(columns)
            if track['point_id'] in native_masks and 'mask' not in track['columns']:
                track['columns'].append('mask')
        previous = {}
        for row in reader:
            identity, frame = int(row['point_id']), int(row['frame'])
            if identity not in tracks or frame <= previous.get(identity, -1):
                raise ValueError('Track rows need known IDs and strictly increasing source frames per ID')
            previous[identity] = frame
            track = tracks[identity]
            category = row.get('category') or track['category']
            if track['category'] != 'unassigned' and category != track['category']:
                raise ValueError('A track cannot change category between samples')
            track['category'] = category
            backend = row.get('backend') or original.get('tracker', 'unknown')
            if track['backend'] is not None and track['backend'] != backend:
                raise ValueError('A track cannot change backend between samples')
            track['backend'] = backend
            if pts is not None:
                if not 0 <= frame < len(pts)-1:
                    raise ValueError('Track source frame is outside the source presentation timeline')
                timestamp = float(pts[frame])
            else:
                timestamp = frame*1e6/original['source_metadata_fps']
            row['timestamp_us'] = timestamp
            if identity in native_masks:
                row['mask'] = _mask_reference(native_masks[identity], frame, output.parent)
                if row['visible'] == '1' and row['mask'] is None:
                    raise ValueError(f'Visible object {identity} frame {frame} lacks its native mask')
            elif row.get('mask'):
                mask = _json_value(row['mask'], 'mask')
                if isinstance(mask, dict) and mask.get('path'):
                    mask['path'] = _relative(mask['path'], csv_path.parent, output.parent)
                row['mask'] = mask
            track['samples'].append([_json_value(row.get(field), field) for field in track['columns']])
    for track in tracks.values():
        track['backend'] = track['backend'] or original.get('tracker', 'unknown')
    for key in _PER_TRACK:
        metadata.pop(key, None)
    collection = dict(schema_version=SCHEMA_VERSION, kind=KIND, metadata=metadata, tracks=list(tracks.values()))
    require_no_output_references(collection)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name('.'+target.name+'.partial-'+uuid4().hex)
    try:
        write_json(pending, collection)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return target


def load_tracks_json(path):
    """Read and validate structural/finite guarantees without loading a model."""
    path = contained_path(path, 'data')
    value = json.loads(path.read_text())
    if (not isinstance(value, dict) or value.get('kind') != KIND or value.get('schema_version') != SCHEMA_VERSION
            or not isinstance(value.get('metadata'), dict) or not isinstance(value.get('tracks'), list)):
        raise ValueError('Expected an rgb_track_collection schema version 1')
    require_no_output_references(value)
    identities = set()
    for track in value['tracks']:
        if 'preferred_tracker' in track:
            from .point_categories import normalize_point_labels
            label = normalize_point_labels([{key: track[key] for key in
                ('category', 'properties', 'preferred_tracker') if key in track}], 1)[0]
            track.pop('preferred_tracker', None)
            track.update(label)
        identity = track.get('point_id')
        if isinstance(identity, bool) or not isinstance(identity, int) or identity < 0 or identity in identities:
            raise ValueError('Track collection IDs must be distinct nonnegative integers')
        identities.add(identity)
        columns = track.get('columns')
        if (not isinstance(columns, list) or len(set(columns)) != len(columns) or
                not {'frame', 'timestamp_us', 'x', 'y', 'visible'} <= set(columns) or set(columns) & _REPEATED):
            raise ValueError('Track sample columns must describe source frame/time, center and visibility')
        previous = -1
        for sample in track.get('samples', []):
            if not isinstance(sample, list) or len(sample) != len(columns):
                raise ValueError('Each track sample must match its columns')
            row = dict(zip(columns, sample))
            frame = row['frame']
            if isinstance(frame, bool) or not isinstance(frame, int) or frame <= previous or row['visible'] not in (0, 1):
                raise ValueError('Track sample source frames/visibility are invalid')
            if any(not isinstance(row[key], (float, int)) or isinstance(row[key], bool) or
                   not math.isfinite(row[key]) for key in ('timestamp_us', 'x', 'y')):
                raise ValueError('Track sample center/timestamp must be finite')
            previous = frame
        # Also reject nonfinite values in optional H/quality fields and masks.
        json.dumps(track, allow_nan=False)
    return value


def materialize_tracks(path):
    """Return a deterministic data-local CSV compatibility view, or path unchanged."""
    path = contained_path(path, 'data')
    return _materialize(path, set()) if is_track_json(path) else path


def _materialize(path, seen):
    if path in seen:
        raise ValueError('Circular JSON correction provenance')
    value = load_tracks_json(path)
    digest = _digest(path)
    output = path.parent/'.track-json'/f'{path.stem}-{digest[:24]}'/'points.csv'
    metadata = _rebase_metadata(value['metadata'], path.parent, output.parent)
    manual = metadata.get('manual_edits')
    if manual and manual.get('base_format') == KIND:
        canonical = _path(manual['base_tracks'], output.parent)
        base_digest = _digest(canonical)
        if manual.get('base_tracks_sha256') != base_digest or manual.get('base_metadata_sha256') != base_digest:
            raise ValueError('Original JSON tracks changed since the manual export')
        base = _materialize(canonical, seen | {path})
        manual.update(base_tracks=os.path.relpath(base, output.parent),
                      base_tracks_sha256=_digest(base), base_metadata_sha256=_digest(base.with_suffix('.json')))
        manual.pop('base_format', None)
    sidecar = output.with_suffix('.json')
    if output.is_file() and sidecar.is_file():
        cached = json.loads(sidecar.read_text())
        if (cached.get('json_source', {}).get('sha256') == digest and
                cached.get('tracks_sha256') == _digest(output)):
            return output
    tracks = value['tracks']
    metadata.update(kind='rgb_point_tracks', tracks=output.name,
        point_ids=[track['point_id'] for track in tracks],
        query_frames=[track['reference']['frame'] for track in tracks],
        query_points_xy=[track['reference']['point_xy'] for track in tracks],
        query_patches=[deepcopy(track['reference'].get('patch', {})) for track in tracks],
        point_labels=[dict(category=track['category'], properties=track.get('properties', []),
            **({'preferred_tracker': track['preferred_tracker']} if 'preferred_tracker' in track else {}))
            for track in tracks],
        json_source=dict(path=os.path.relpath(path, output.parent), sha256=digest))
    for patch in metadata['query_patches']:
        if patch.get('mask'):
            patch['mask'] = _relative(patch['mask'], path.parent, output.parent)
    fields = ['frame', 'point_id']
    for track in tracks:
        for field in track['columns']:
            if field not in fields:
                fields.append(field)
    fields.extend(['category', 'backend'])
    def rows(track):
        for sample in track['samples']:
            row = dict(zip(track['columns'], sample))
            mask = row.get('mask')
            if isinstance(mask, dict):
                mask = deepcopy(mask)
                mask['path'] = _relative(mask['path'], path.parent, output.parent)
                row['mask'] = json.dumps(mask, separators=(',', ':'), allow_nan=False)
            row.update(point_id=track['point_id'], category=track['category'], backend=track['backend'])
            yield row
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name('.points-'+uuid4().hex+'.csv')
    pending_metadata = pending.with_suffix('.json')
    try:
        with pending.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for row in heapq.merge(*(rows(track) for track in tracks),
                                  key=lambda row: (row['frame'], row['point_id'])):
                writer.writerow(row)
        metadata.update(tracks_bytes=pending.stat().st_size, tracks_sha256=_digest(pending))
        require_no_output_references(metadata)
        write_json(pending_metadata, metadata)
        pending.replace(output)
        pending_metadata.replace(sidecar)
    finally:
        pending.unlink(missing_ok=True)
        pending_metadata.unlink(missing_ok=True)
    return output
