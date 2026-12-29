"""Read-only preflight and execution of user-selected, per-feature model runs."""
from collections import defaultdict
from concurrent.futures import CancelledError
from dataclasses import dataclass
import json
from pathlib import Path

from .backends import NEURAL_POINTS
from .annotations import read_reference_file, reference_path
from .category_tracking import CategoryProcessor, ITEM_ERRORS
from .point_categories import POINT_CATEGORIES, preferred_tracker, subset_reference
from .tapnextpp import contained_path
from .workflow import Cancelled, artifact_paths, check_cancel


@dataclass(frozen=True)
class ModelJob:
    video: Path
    category: str
    backend: str
    options: dict
    reference: dict
    paths: dict
    targets: tuple

    @property
    def tracks(self):
        return self.paths['tracks']


@dataclass(frozen=True)
class TrackingPlan:
    jobs: tuple
    skipped: tuple
    conflicts: tuple


def _under(paths, name):
    return {key: path.parent / name / path.name for key, path in paths.items()}


class _SamObjects(CategoryProcessor):
    """Never replace an existing mixed-category collection with just objects."""
    def paths_for(self, video):
        return _under(super().paths_for(video), self.sam_backend)


def _point_paths(video, backend, options, category):
    model = 'similarity' if backend == 'klt' else options.get('motion_model', 'similarity')
    paths = artifact_paths(video, backend, motion_model=model)
    if backend == "bootstapir":
        return paths  # 3D points only. _targets protects manual edits.
    default = 'physical' if backend == 'tapnextpp' else 'planar'
    scoped = _under(paths, category)
    # Separate cross-model runs and protect previous mixed-category exports.
    if category != default or scoped['tracks'].exists():
        return scoped
    metadata = paths['tracks'].with_suffix('.json')
    if metadata.is_file():
        saved = json.loads(metadata.read_text())
        if not saved.get('point_labels') or saved.get('manual_edits') or any(
                label.get('category') != category for label in saved.get('point_labels', [])):
            return scoped
    return paths


def _sam_files(video, backend, ids):
    from ..mask_tracking.workflow import artifact_paths as mask_paths
    for identity in ids:
        yield mask_paths(video, backend, f'point_{identity}')['tracks'] / 'metadata.json'


def _snapshot(files):
    """Only occupied destinations need consent. An empty folder is harmless."""
    state = []
    for path in files:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f'Expected a regular model output file at {path}')
        stat = path.stat() if path.exists() else None
        state.append((path, (stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat else None))
    return tuple(state)


def _targets(paths, backend, video, reference):
    tracks = paths['tracks']
    files = [tracks]
    if tracks.suffix == '.csv':
        files.append(tracks.with_suffix('.json'))
        if backend not in NEURAL_POINTS:
            files.append(tracks.with_suffix('.quality.csv'))
    elif backend in ('sam21', 'sam31'):
        base = tracks.parent / 'native/composed/points.csv'
        files.extend((base, base.with_suffix('.json')))
        files.extend(_sam_files(video, backend, reference['point_ids']))
    # A custom correction name may coincide with a model subdirectory.
    # Never offer to replace a human save as though it were a prediction.
    from .comparison_sources import _meta
    for path in files:
        if path.suffix == '.json' and path.is_file():
            metadata = _meta(path)
            if metadata.get('manual_edits') or metadata.get('manual_correction'):
                raise ValueError(f'This destination contains manual corrections: {path}')
    return _snapshot(files)


def _routes(reference, categories, backend, object_backend, sam_backend='sam31'):
    groups = defaultdict(list)
    for index, label in enumerate(reference['point_labels']):
        category = label['category']
        if category not in categories:
            continue
        patch = reference['patches'][index] if 'patches' in reference else {}
        flags = set(label['properties'])
        if 'needs_review' in flags or (flags & {'mask_required', 'needs_mask'} and not patch.get('mask')):
            continue
        if category == 'object_center':
            model = (sam_backend if backend is None and label.get('preferred_tracker') == 'sam'
                     else object_backend)
            if model == 'ostrack' and not (patch.get('bbox_xywh') or patch.get('mask')):
                continue
        else:
            model = backend or preferred_tracker(label) or 'klt-template'
        groups[model, category].append(index)
    return groups


def plan_tracking(processor, videos, categories, *, object_backend='ostrack', ostrack_options=None):
    """Plan saved references only, without opening videos, loading models or writing files."""
    from . import ostrack
    categories = tuple(categories)
    if not categories or not set(categories) <= set(POINT_CATEGORIES):
        raise ValueError('Select at least one feature type to track.')
    auto = isinstance(processor, CategoryProcessor)
    backend = None if auto else processor.backend
    if backend == 'bootstapir' and set(categories) != {'physical'}:
        raise ValueError('Online BootsTAPIR supports only 3D points.')
    if backend == 'ostrack':
        if set(categories) != {'object_center'}:
            raise ValueError('OSTrack requires object boxes. Select only Objects.')
        object_backend, ostrack_options = backend, processor.backend_options
    elif backend and 'object_center' in categories:
        raise ValueError('Select a point type or switch to automatic tracking for objects.')
    if object_backend not in ('ostrack', 'sam21', 'sam31'):
        raise ValueError('Choose OSTrack, SAM 2.1 or SAM 3.1 for objects.')
    if auto and object_backend != 'ostrack' and processor.sam_backend != object_backend:
        raise ValueError('Choose the same SAM version for object tracking and SAM settings.')
    jobs, skipped = [], []
    for video in dict.fromkeys(contained_path(v, 'data') for v in videos):
        path = reference_path(video, processor.source_root)
        if not path.is_file():
            skipped.append(dict(video=str(video), reason='No saved references'))
            continue
        reference = read_reference_file(path)
        groups = _routes(reference, categories, backend, object_backend,
                         processor.sam_backend if auto else None)
        if not groups:
            skipped.append(dict(video=str(video), reason='No ready references of the selected types'))
        for (model, category), indices in groups.items():
            selected = subset_reference(reference, indices)
            if model == 'ostrack':
                options = ostrack.options_for(ostrack_options)
                paths = ostrack.paths_for(video, options)
            elif model in ('sam21', 'sam31'):
                options = {}
                paths = _under(processor.paths_for(video), model)
            else:
                options = processor.backend_options if not auto else (
                    processor.klt_options if model == 'klt-template' else {})
                paths = _point_paths(video, model, options, category)
            jobs.append(ModelJob(video, category, model, options, selected, paths,
                                 _targets(paths, model, video, selected)))
    jobs.sort(key=lambda job: (job.backend.startswith('sam'), job.backend))
    conflicts = tuple(path for job in jobs for path, stat in job.targets if stat is not None)
    return TrackingPlan(tuple(jobs), tuple(skipped), conflicts)


def existing_category_tracks(processor, videos):
    """Legacy mixed-output CLI preflight, including its native model files."""
    conflicts = []
    for video in videos:
        path = reference_path(video, processor.source_root)
        if not path.is_file():
            continue
        ref = read_reference_file(path)
        routes = _routes(ref, processor.categories, None, processor.sam_backend, processor.sam_backend)
        if not routes:
            continue
        files = [processor.paths_for(video)['tracks']]
        buckets = {'klt-template': 'planar', 'tapnextpp': 'physical'}
        selected = {'composed'} | {buckets[model] for model, _ in routes if model in buckets}
        files.extend(processor.native_paths_for(video, key)['tracks'] for key in sorted(selected))
        indices = routes.get((processor.sam_backend, 'object_center'))
        if indices:
            files.extend(_sam_files(video, processor.sam_backend, subset_reference(ref, indices)['point_ids']))
        conflicts.extend(path for path in files if path.is_file())
    return tuple(conflicts)


def run_tracking(processor, plan, *, overwrite=False, mode='track', overlay_fps=None,
                 max_width=1280, render_options=None, progress=None, cancel=None):
    """Execute approved jobs. Models publish via their native staged writers."""
    if mode not in ('track', 'both'):
        raise ValueError('Choose tracking or tracking with overlays.')
    if plan.conflicts and not overwrite:
        raise FileExistsError(f'Confirm replacement of existing model GT first: {plan.conflicts[0]}')
    points = getattr(processor, 'point_processor', processor)
    original = points.backend, points.backend_options
    results, errors, skipped = [], [], list(plan.skipped)
    common = dict(overlay_fps=overlay_fps, max_width=max_width, render_options=render_options,
                  progress=progress, cancel=cancel, force=True)
    masks = []
    try:
        for i, job in enumerate(plan.jobs, 1):
            check_cancel(cancel)
            if job.targets != _snapshot(path for path, _ in job.targets):
                raise FileExistsError(f'Tracks changed after confirmation. Check and retry: {job.tracks}')
            if progress:
                progress(f'[{i}/{len(plan.jobs)}] {job.video.name} · {job.category} · {job.backend}')
            if job.backend in ('sam21', 'sam31'):
                masks.append(job)
                continue
            try:
                points.set_backend(job.backend, job.options)
                result = points.process(job.video, job.reference, output_paths=job.paths,
                                        overlay=mode == 'both', **common)
                if not result.get('output'):
                    raise ValueError(f"No predictions saved: {result.get('skipped')}")
                results.append(dict(result, video=str(job.video), category=job.category, backend=job.backend))
            except (Cancelled, CancelledError):
                raise
            except ITEM_ERRORS as exc:
                errors.append(dict(video=str(job.video), backend=job.backend, error=str(exc)))
                if progress:
                    progress(f'{job.video.name} · {job.backend} failed: {exc}')
        if masks:
            # Share SAM's bounded movie sessions and memory fallback across the
            # queue. The category processor releases the prior GPU owner first.
            model = masks[0].backend
            sam = _SamObjects(points, categories=['object_center'], sam_backend=model,
                sam_options=processor.sam_options, min_sam_score=processor.min_sam_score,
                mask_processor_factory=processor.mask_processor_factory, klt_options=processor.klt_options)
            batch = sam._run([job.video for job in masks], mode=mode,
                references={str(job.video): job.reference for job in masks}, **common)
            results.extend(dict(item, category='object_center', backend=model) for item in batch['results'])
            errors.extend(batch['failures'])
            skipped.extend(batch['skipped'])
    finally:
        points.set_backend(*original)
    if errors and not results:
        raise ValueError(f"Tracking failed: {errors[0]['error']}")
    summary = (f"{len(results)} model run{'s' if len(results) != 1 else ''} saved, "
               f"{len(skipped)} video{'s' if len(skipped) != 1 else ''} skipped, "
               f"{len(errors)} error{'s' if len(errors) != 1 else ''}")
    if errors:
        summary += f" · {errors[0]['error']}"
    return dict(output=summary, results=results, skipped=skipped, errors=errors)
