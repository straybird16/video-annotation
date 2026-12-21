"""Uniform corrected names, folder rendering and data-local ready label exports."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from video_annotation.common.validation import require_no_output_references
from .manual_tracks import TrackEdits
from .tapnextpp import ROOT, contained_path, write_json
from .workflow import check_cancel


def _name(name, *, json_base=False):
    value = Path(name)
    if (value.is_absolute() or '..' in value.parts or value.suffix.lower() not in ('.csv', '.json')
            or any(p.startswith('.') for p in value.parts)):
        raise ValueError('Corrected name must be a relative CSV or JSON path, such as corrected/tracks.json')
    if json_base and value.name == 'points.csv':
        value = value.with_name('tracks.json')
    return value


def _manual_metadata(path):
    """Read correction metadata without mistaking legacy sidecars for tracks."""
    path = Path(path)
    metadata = path if path.suffix.lower() == '.json' else path.with_suffix('.json')
    if not metadata.is_file():
        return None
    value = json.loads(metadata.read_text())
    if not isinstance(value, dict):
        return None
    if path.suffix.lower() == '.json':
        if value.get('kind') != 'rgb_track_collection':
            return None
        value = value.get('metadata')
    return value if isinstance(value, dict) and value.get('kind') == 'rgb_point_tracks' else None


def save_review(model, *, mode='named', name='corrected/points.csv', tail='keep', join_frame=None):
    if mode not in ('named', 'copy'):
        raise ValueError('Save mode must be named or copy')
    base = Path(getattr(model, 'public_tracks', model.tracks))
    relative = name if mode == 'named' else 'manual/points.csv'
    output = base.parent/_name(relative, json_base=base.suffix.lower() == '.json')
    return model.save(output, tail=tail, join_frame=join_frame)


def preferred_tracks(base, name='corrected/points.csv'):
    """Prefer saved human corrections; retain the base when none were saved."""
    base = Path(base)
    json_base = base.suffix.lower() == '.json'
    alternatives = (_name(name, json_base=json_base), _name(name),
                    _name('manual/points.csv', json_base=json_base), Path('manual/points.csv'))
    for relative in dict.fromkeys(alternatives):
        path = base.parent/relative
        if not path.is_file():
            continue
        value = _manual_metadata(path)
        if value is None:
            raise ValueError(f'Corrected tracks lack metadata: {path}')
        if not value.get('manual_edits'):
            raise ValueError(f'Expected saved manual corrections at {path}')
        return path
    return base


def named_tracks(master, name='corrected/points.csv'):
    """Select only corrected exports with the exact requested relative suffix."""
    master, suffix = contained_path(master, 'data'), _name(name)
    if not master.is_dir():
        raise ValueError(f'Track master folder does not exist: {master}')
    # Default names cover the new JSON contract and existing CSV labels. Prefer
    # one public JSON per family when both versions are present; never discover
    # disposable materializations below hidden cache directories.
    suffixes = list(dict.fromkeys((_name(name, json_base=True), suffix)))
    results = {}
    for selected in suffixes:
        for path in sorted(master.rglob(selected.name)):
            parts = path.relative_to(master).parts
            if any(p.startswith('.') for p in parts) or tuple(parts[-len(selected.parts):]) != selected.parts:
                continue
            value = _manual_metadata(path)
            if value is not None and value.get('manual_edits'):
                family = path.parents[len(selected.parts)-1]
                results.setdefault(family, path)
    return sorted(results.values())


def render_named_tracks(master, name='corrected/points.csv', destination=None, *,
                        fps=None, max_width=1280, render_options=None, progress=None, cancel=None,
                        reacquire_seconds=None):
    from .render import render_tracks
    master = contained_path(master, 'data')
    destination = contained_path(destination or ROOT/'outputs/videos/point_tracks', 'outputs')
    selected = named_tracks(master, name)
    if not selected:
        raise ValueError(f'No corrected tracks named {name} found under {master}')
    track_root = (ROOT/'data/pseudo-ground-truths/point_tracks').resolve()
    results = []
    for index, tracks in enumerate(selected):
        check_cancel(cancel)
        if progress:
            progress(f'[{index+1}/{len(selected)}] Render {tracks.relative_to(master)}')
        relative = tracks.relative_to(track_root if tracks.is_relative_to(track_root) else master)
        results.append(render_tracks(tracks, destination/relative.with_suffix('.mp4'),
            fps=fps, max_width=max_width, render_options=render_options, progress=progress, cancel=cancel,
            reacquire_seconds=reacquire_seconds))
    return {'output': str(destination), 'results': results, 'tracks': len(results)}


def export_ready_tracks(master, name, destination, *, progress=None, cancel=None):
    """Copy selected labels/sidecars; keep shared videos/bases in canonical data.

    Rebase dependencies into data rather than duplicate source videos. The whole
    data folder remains the publication unit, as for other repository labels.
    """
    master, destination = contained_path(master, 'data'), contained_path(destination, 'data')
    if destination.is_relative_to(master) or master.is_relative_to(destination):
        raise ValueError('Ready master must be separate from the source master')
    if destination.exists():
        raise ValueError('Choose a new ready master folder; existing releases are not overwritten')
    selected = named_tracks(master, name)
    if not selected:
        raise ValueError(f'No corrected tracks named {name} found under {master}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name('.'+destination.name+'.partial-'+uuid4().hex)
    pending.mkdir()
    results = []
    try:
        for index, tracks in enumerate(selected):
            check_cancel(cancel)
            # Validate base hashes/anchors and source identity before release.
            from .track_json import export_tracks_json, is_track_json, materialize_tracks
            json_tracks = is_track_json(tracks)
            opened = materialize_tracks(tracks) if json_tracks else tracks
            model = TrackEdits(opened)
            relative = tracks.relative_to(master)
            target, staged = destination/relative, pending/relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            if json_tracks:
                export_tracks_json(opened, staged, destination=target)
            else:
                metadata = deepcopy(json.loads(tracks.with_suffix('.json').read_text()))
                metadata['tracks'] = target.name
                metadata['source_video'] = os.path.relpath(model.video, target.parent)
                metadata['manual_edits']['base_tracks'] = os.path.relpath(model.tracks, target.parent)
                for patch in metadata.get('query_patches', []):
                    if patch.get('mask'):
                        patch['mask'] = os.path.relpath(tracks.parent/patch['mask'], target.parent)
                require_no_output_references(metadata)
                shutil.copy2(tracks, staged)
                write_json(staged.with_suffix('.json'), metadata)
            results.append(str(target.relative_to(ROOT/'data')))
            if progress:
                progress(f'[{index+1}/{len(selected)}] Export {relative}')
        write_json(pending/'manifest.json', {'kind': 'reviewed_point_track_release', 'schema_version': 1,
            'tracks': results, 'name': str(_name(name)), 'path_base': 'data',
            'dependencies': 'source videos and immutable original predictions remain in canonical data folders'})
        check_cancel(cancel)
        pending.replace(destination)
    finally:
        if pending.exists():
            shutil.rmtree(pending)
    return {'output': str(destination), 'tracks': len(results), 'files': results}
