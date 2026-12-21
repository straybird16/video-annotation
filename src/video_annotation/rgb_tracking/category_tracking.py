"""Sequential category routing over the existing point and mask processors.

This module composes saved exports; it implements no tracking or rendering model.
Object centers are the tight-mask bounding-box centers from the shared geometry
export. Native per-frame SAM masks remain available alongside those centers.
"""
from contextlib import ExitStack
from concurrent.futures import CancelledError
from copy import deepcopy
import csv
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import cv2

from video_annotation.common.source_paths import video_key
from video_annotation.common.validation import require_no_output_references
from video_annotation.common.video import probe_video
from .annotations import validate_reference
from .tapnextpp import ROOT, contained_path, write_json
from .video_geometry import DISPLAY_COORDINATE_SPACE, VIDEO_GEOMETRY_VERSION, display_rotation
from .workflow import Cancelled, POSE_COLUMNS, archive_files, check_cancel, file_digest

CATEGORIES = ('planar', 'physical', 'object_center')
ITEM_ERRORS = (ValueError, ImportError, OSError, RuntimeError, subprocess.SubprocessError, csv.Error, cv2.error)


def select_ready_references(reference, video, categories=CATEGORIES, default_radius=32):
    """Select ready queries without loading a model or changing target identity.

    Pending annotations never become an automatic SAM mask request. Validate
    supports individually so one missing/invalid mask does not discard peers.
    Legacy references without readiness properties retain their old behavior.
    """
    from .point_categories import normalize_point_labels, subset_reference
    from .regions import load_patch_regions
    labels = normalize_point_labels(reference.get('point_labels'), len(reference['points_xy']))
    ready, skipped = [], []
    for index, (identity, label) in enumerate(zip(reference['point_ids'], labels)):
        category, properties = label['category'], set(label['properties'])
        if category not in categories:
            reason = 'Unassigned category' if category == 'unassigned' else 'Category not selected'
        elif 'needs_review' in properties:
            reason = 'Pending reference needs_review'
        else:
            requires_mask = bool(properties & {'mask_required', 'needs_mask'})
            try:
                _, masks = load_patch_regions(subset_reference(reference, [index]), video, default_radius)
                if requires_mask and masks[0] is None:
                    reason = 'Pending mask_required: valid initial mask is missing'
                else:
                    ready.append(index)
                    continue
            except (Cancelled, CancelledError):
                raise
            except ITEM_ERRORS as exc:
                reason = f'Pending invalid initial support: {type(exc).__name__}: {exc}'
        skipped.append(dict(point_id=identity, reason=reason))
    return ready, skipped


def normalize_options(value=None):
    """Validate portable session controls without importing a model runtime."""
    value = {} if value is None else value
    defaults = dict(enabled=False, categories=list(CATEGORIES), sam_backend='sam31', min_sam_score=.85,
                    klt_options=None, sam_options=None)
    if not isinstance(value, dict) or set(value)-set(defaults):
        raise ValueError('Unknown category tracking setting')
    result = {**defaults, **value}
    if not isinstance(result['enabled'], bool):
        raise ValueError('Category tracking enabled must be boolean')
    categories = result['categories']
    if (not isinstance(categories, (list, tuple)) or not categories or
            any(item not in CATEGORIES for item in categories) or len(set(categories)) != len(categories)):
        raise ValueError('Choose one or more distinct planar, physical or object_center categories')
    result['categories'] = [category for category in CATEGORIES if category in categories]
    if result['sam_backend'] not in ('sam21', 'sam31'):
        raise ValueError('Category SAM model must be sam21 or sam31')
    score = result['min_sam_score']
    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Minimum SAM score must be between zero and one')
    result['min_sam_score'] = float(score)
    if result['klt_options'] is not None:
        from .backends import validate_backend_options
        result['klt_options'] = validate_backend_options('klt-template', result['klt_options'])
    if result['sam_options'] is not None:
        from video_annotation.mask_tracking.workflow import options_for
        result['sam_options'] = options_for(result['sam_backend'], result['sam_options'])
    return result


def _release_point(processor):
    tracker = getattr(processor, 'tracker', None)
    processor.tracker = processor.provenance = processor.loaded_identity = None
    if tracker is not None:
        from .backends import close_tracker
        close_tracker(tracker)


class CategoryProcessor:
    """Route semantic categories through preferred backends, restoring the model.

    The queue is processed one backend at a time, so TAPNext++ and SAM are never
    resident together and SAM loads once for all selected objects/videos. Existing
    unlabeled references stay unlabeled and are skipped by this opt-in route.
    """

    def __init__(self, point_processor, *, categories=CATEGORIES, sam_backend='sam31',
                 sam_options=None, min_sam_score=.85, klt_options=None,
                 mask_processor_factory=None):
        if klt_options is None:
            klt_options = point_processor.backend_options if point_processor.backend.startswith('klt') else {}
        settings = normalize_options(dict(categories=list(categories), sam_backend=sam_backend,
            min_sam_score=min_sam_score, klt_options=klt_options, sam_options=sam_options))
        self.point_processor = point_processor
        self.categories = settings['categories']
        self.sam_backend, self.min_sam_score = settings['sam_backend'], settings['min_sam_score']
        self.sam_options = settings['sam_options']
        self.klt_options = settings['klt_options']
        self.mask_processor_factory = mask_processor_factory
        self.source_root = point_processor.source_root
        self._processing = False
        self.mask_processor = None

    @property
    def reacquire_seconds(self):
        return self.point_processor.reacquire_seconds

    def paths_for(self, video):
        key = video_key(video)
        return dict(tracks=ROOT/'data/pseudo-ground-truths/point_tracks'/key/'categorized/tracks.json',
                    overlay=ROOT/'outputs/videos/point_tracks'/key/'categorized/points.mp4',
                    profile=ROOT/'outputs/runs/point_tracks'/key/'categorized/profile.json')

    def native_paths_for(self, video, category):
        """Keep routed subsets separate from ordinary all-ID predictions."""
        paths = self.paths_for(video)
        return {key: path.parent/'native'/category/('points.csv' if key == 'tracks' else path.name)
                for key, path in paths.items()}

    def close(self):
        if self.mask_processor is not None:
            tracker = getattr(self.mask_processor, 'tracker', None)
            if tracker is not None:
                tracker.close()
                self.mask_processor.tracker = None
            self.mask_processor = None

    def _sam(self):
        if self.mask_processor is None:
            from video_annotation.mask_tracking.workflow import Processor
            factory = self.mask_processor_factory or Processor
            self.mask_processor = factory(self.sam_backend, self.sam_options,
                max_frames=self.point_processor.max_frames, source_root=self.source_root)
        return self.mask_processor

    def _reference(self, video, reference=None):
        source = probe_video(video)[0]
        if reference is None:
            from .annotations import read_reference_file, reference_path
            reference = read_reference_file(reference_path(video, self.source_root))
        # Geometry/ownership are video-wide; masks are checked per query by the
        # readiness gate so a missing pending mask cannot poison valid peers.
        geometry = {key: value for key, value in reference.items() if key != 'patches'}
        value = validate_reference(geometry, video, source['width'], source['height'], source=source)
        patches = reference.get('patches')
        if patches is not None and (not isinstance(patches, list) or len(patches) != len(value['points_xy'])):
            raise ValueError('Patches must align with reference points')
        value['patches'] = patches if patches is not None else [dict(radius=self.klt_options.get('patch_radius', 32))
                                                             for _ in value['points_xy']]
        return value

    def process(self, video, reference=None, *, overlay=False, force=False,
                overlay_fps=None, max_width=1280, progress=None, cancel=None, render_options=None):
        result = self._run([video], references={str(Path(video).resolve()): reference},
            mode='both' if overlay else 'track', force=force, overlay_fps=overlay_fps,
            max_width=max_width, progress=progress, cancel=cancel, render_options=render_options)
        return result['results'][0] if result['results'] else result

    def process_all(self, videos, *, mode='track', overlay_fps=None, max_width=1280,
                    progress=None, cancel=None, force=False, render_options=None,
                    corrected_name='corrected/points.csv'):
        return self._run(videos, mode=mode, overlay_fps=overlay_fps, max_width=max_width,
            progress=progress, cancel=cancel, force=force, render_options=render_options,
            corrected_name=corrected_name)

    def _run(self, videos, *, mode, references=None, overlay_fps=None, max_width=1280,
             progress=None, cancel=None, force=False, render_options=None,
             corrected_name='corrected/points.csv'):
        if mode not in ('track', 'both', 'render'):
            raise ValueError('Batch mode must be track, render or both')
        if self._processing:
            raise ValueError('A category-tracking job is already running')
        from .point_categories import normalize_point_labels, preferred_tracker, subset_reference
        from .publication import preferred_tracks
        from .render import render_tracks
        processor = self.point_processor
        original = processor.backend, deepcopy(processor.backend_options)
        absent = object()
        original_paths = processor.__dict__.get('paths_for', absent)
        jobs, results, skipped, failures = [], [], [], []
        def failed(video, stage, exc, *, job=None, category=None, backend=None, ids=()):
            item = dict(video=str(video), stage=stage, error=f'{type(exc).__name__}: {exc}')
            if category is not None:
                item.update(category=category, point_ids=list(ids))
            if backend is not None:
                item['backend'] = backend
            failures.append(item)
            if job is not None:
                job['failures'].append(item)
                for identity in ids:
                    job['skipped'].append(dict(point_id=identity, reason=f'{stage} failed: {item["error"]}'))
            if progress:
                progress(f'{Path(video).name}: {stage} failed; skipped item: {item["error"]}')
        def finalize(job):
            if job.get('finalized'):
                return
            check_cancel(cancel)
            job['finalized'] = True
            if not job['exports'] and not job['masks']:
                skipped.append(dict(video=str(job['video']), reason='No selected trackable references',
                                    points=job['skipped'], failures=job['failures']))
                return
            try:
                result = self._merge(job, cancel=cancel)
            except (Cancelled, CancelledError):
                raise
            except ITEM_ERRORS as exc:
                failed(job['video'], 'collection export', exc, job=job)
                skipped.append(dict(video=str(job['video']), reason='Collection export failed; native exports retained',
                                    failures=job['failures']))
                return
            result['status'] = 'partial' if job['failures'] or any(
                item['reason'].startswith('Pending') for item in job['skipped']) else 'complete'
            if mode == 'both':
                try:
                    result['overlay'] = render_tracks(result['output'], self.paths_for(job['video'])['overlay'],
                        fps=overlay_fps, max_width=max_width, force=force, cancel=cancel,
                        progress=progress, render_options=render_options, reacquire_seconds=self.reacquire_seconds)
                except (Cancelled, CancelledError):
                    raise
                except ITEM_ERRORS as exc:
                    failed(job['video'], 'render', exc, job=job)
                    result['status'] = 'partial'
            result['failures'] = job['failures']
            if job.get('sam_memory_retries'):
                result['sam_memory_retries'] = job['sam_memory_retries']
            results.append(result)
            try:
                write_json(self.paths_for(job['video'])['profile'], result)
            except OSError as exc:
                failed(job['video'], 'profile save', exc, job=job)
                result['status'] = 'partial'
        self._processing = True
        try:
            for video in videos:
                check_cancel(cancel)
                try:
                    video = contained_path(video, 'data')
                    if mode == 'render':
                        path = preferred_tracks(self.paths_for(video)['tracks'], corrected_name)
                        if not path.is_file() or not path.with_suffix('.json').is_file():
                            skipped.append(dict(video=str(video), reason='No categorized predictions'))
                            continue
                        paths = self.paths_for(video)
                        relative = path.relative_to(paths['tracks'].parent)
                        output = (paths['overlay'] if path == paths['tracks'] else
                                  paths['overlay'].parent/relative.with_suffix('.mp4'))
                        result = render_tracks(path, output, fps=overlay_fps, max_width=max_width,
                            force=force, cancel=cancel, progress=progress, render_options=render_options,
                            reacquire_seconds=self.reacquire_seconds)
                        results.append(dict(result, status='complete', video=str(video)))
                        continue
                    ref = self._reference(video, (references or {}).get(str(video)))
                    labels = normalize_point_labels(ref.get('point_labels'), len(ref['points_xy']))
                    ref['point_labels'] = labels
                    ready, point_skips = select_ready_references(ref, video, self.categories,
                                                                 self.klt_options.get('patch_radius', 32))
                    selected_starts = [ref['point_frames'][index] for index in ready]
                    if (selected_starts and processor.max_frames is not None and
                            max(selected_starts) >= min(selected_starts)+processor.max_frames):
                        raise ValueError('The frame limit excludes a selected reference; increase max_frames')
                except (Cancelled, CancelledError):
                    raise
                except FileNotFoundError:
                    skipped.append(dict(video=str(video), reason='No saved points'))
                    continue
                except ITEM_ERRORS as exc:
                    stage = 'render' if mode == 'render' else 'reference'
                    failed(video, stage, exc)
                    skipped.append(dict(video=str(video), reason=f'{stage} failed'))
                    continue
                routes = {backend: [i for i in ready if preferred_tracker(labels[i], self.sam_backend) == backend]
                          for backend in ('klt-template', 'tapnextpp', self.sam_backend)}
                last_backend = next((backend for backend in reversed(routes) if routes[backend]), None)
                jobs.append(dict(video=video, reference=ref, exports=[], masks=[], skipped=point_skips,
                                 ready=ready, routes=routes, last_backend=last_backend, failures=[]))
                if progress:
                    for item in point_skips:
                        progress(f'{video.name}: skipped point {item["point_id"]}: {item["reason"]}')
            # Legacy folder names identify execution buckets, not task labels:
            # physical points may prefer KLT and planar points may prefer TAP.
            buckets = (('klt-template', 'planar'), ('tapnextpp', 'physical'), (self.sam_backend, 'object_center'))
            for backend, bucket in (() if mode == 'render' else buckets):
                active = [(job, job['routes'][backend]) for job in jobs]
                active = [(job, indices) for job, indices in active if indices]
                if not active:
                    continue
                check_cancel(cancel)
                try:
                    if backend == self.sam_backend:
                        _release_point(processor)
                    else:
                        processor.set_backend(backend, self.klt_options if backend == 'klt-template' else {})
                        processor.paths_for = lambda video, bucket=bucket: self.native_paths_for(video, bucket)
                except (Cancelled, CancelledError):
                    raise
                except ITEM_ERRORS as exc:
                    for job, indices in active:
                        categories = {job['reference']['point_labels'][index]['category'] for index in indices}
                        failed(job['video'], 'model setup', exc, job=job,
                               category=next(iter(categories)) if len(categories) == 1 else 'mixed', backend=backend,
                               ids=[job['reference']['point_ids'][index] for index in indices])
                        if backend == job['last_backend']:
                            finalize(job)
                    continue
                for job, indices in active:
                    video, ref = job['video'], subset_reference(job['reference'], indices)
                    if progress:
                        progress(f'{backend}: {video.name} ({len(indices)} point(s))')
                    # Native point processors handle a video's queries together;
                    # SAM object references are independent recoverable items.
                    items = [subset_reference(ref, [i]) for i in range(len(indices))] if backend == self.sam_backend else [ref]
                    for item in items:
                        check_cancel(cancel)
                        try:
                            if backend == self.sam_backend:
                                self._objects(job, item, force=force, progress=progress, cancel=cancel)
                            else:
                                result = processor.process(video, item, force=force, cancel=cancel, progress=progress)
                                job['exports'].append((bucket, Path(result['output'])))
                        except (Cancelled, CancelledError):
                            raise
                        except ITEM_ERRORS as exc:
                            categories = {label['category'] for label in item['point_labels']}
                            category = next(iter(categories)) if len(categories) == 1 else 'mixed'
                            failed(video, 'tracking', exc, job=job, category=category,
                                   backend=backend, ids=item['point_ids'])
                            # A failed native state is not safe to reuse. The
                            # next independent item may initialize it afresh.
                            try:
                                self.close() if backend == self.sam_backend else _release_point(processor)
                            except (Cancelled, CancelledError):
                                raise
                            except ITEM_ERRORS as cleanup_error:
                                failed(video, 'model cleanup', cleanup_error, job=job, category=category, backend=backend)
                    if backend == job['last_backend']:
                        finalize(job)
            for job in jobs:
                finalize(job)  # Entirely pending/unassigned videos have no active backend.
            if mode != 'render':
                order = {str(job['video']): index for index, job in enumerate(jobs)}
                results.sort(key=lambda result: order[result['video']])
        finally:
            try:
                self.close()
            except (Cancelled, CancelledError):
                raise
            except ITEM_ERRORS as exc:
                failed('batch', 'model cleanup', exc)
            finally:
                if original_paths is absent:
                    processor.__dict__.pop('paths_for', None)
                else:
                    processor.paths_for = original_paths
                try:
                    if processor.backend != original[0] or processor.backend_options != original[1]:
                        processor.set_backend(*original)
                finally:
                    self._processing = False
        complete = sum(result['status'] == 'complete' for result in results)
        partial = sum(result['status'] == 'partial' for result in results)
        return dict(output=f'{complete} complete video(s); {partial} partial; {len(failures)} failed item(s); {len(skipped)} skipped',
                    results=results, skipped=skipped, failures=failures, complete=complete, partial=partial)

    def _objects(self, job, reference, *, force, progress, cancel):
        """Accept supplied masks; infer missing masks only with reported confidence."""
        from video_annotation.mask_tracking.annotations import reference_path, validate_reference
        from .regions import load_patch_regions
        video = job['video']
        radii, masks = load_patch_regions(reference, video)
        patches = reference.get('patches') or [{} for _ in radii]
        for identity, frame, xy, radius, mask, patch in zip(reference['point_ids'], reference['point_frames'],
                reference['points_xy'], radii, masks, patches):
            check_cancel(cancel)
            roi = f'point_{identity}'
            path = reference_path(video, roi, source_root=self.source_root)
            object_id = identity + 1
            if mask is not None:
                prompt = dict(object_id=object_id, mask=mask)
            elif patch.get('bbox_xywh') is not None:
                # SAM3.1 accepts a box or a click, never both in the same prompt.
                prompt = dict(object_id=object_id, bbox_xywh=patch['bbox_xywh'])
            else:
                # SAM3.1 instance clicks and semantic box prompts are distinct
                # native routes. A query click identifies this object; SAM2.1
                # additionally accepts the clipped annotation circle's box.
                prompt = dict(object_id=object_id, points_xy=[xy], point_labels=[1])
                if self.sam_backend == 'sam21':
                    x0, y0 = np.maximum(np.asarray(xy)-radius, 0)
                    x1, y1 = np.minimum(np.asarray(xy)+radius, [reference['width'], reference['height']])
                    prompt['bbox_xywh'] = [float(x0), float(y0), float(x1-x0), float(y1-y0)]
            ref = validate_reference(dict(frame=frame, prompt=prompt, width=reference['width'],
                height=reference['height'], coordinate_space=DISPLAY_COORDINATE_SPACE,
                display_rotation_degrees=reference.get('display_rotation_degrees', 0)), video, path=path)
            score = None
            if mask is None:
                preview = self._sam().preview(video, ref, progress=progress, cancel=cancel)
                candidates = []
                for key, candidate in preview.masks.items():
                    confidence = preview.scores.get(key)
                    if confidence is not None and np.isfinite(confidence) and confidence >= self.min_sam_score:
                        array = np.asarray(candidate, bool)
                        x, y = np.rint(xy).astype(int)
                        x, y = min(x, reference['width']-1), min(y, reference['height']-1)
                        if array.any() and array[y, x]:
                            candidates.append((float(confidence), array))
                if not candidates:
                    reason = f'Pending: no SAM mask containing the point with confidence >= {self.min_sam_score:g}'
                    job['skipped'].append(dict(point_id=identity, reason=reason))
                    if progress:
                        progress(f'Skipped point {identity}: {reason}')
                    continue
                score, mask = max(candidates, key=lambda item: item[0])
                ref['prompt'] = dict(object_id=object_id, mask=mask)
            # Dedicated names never replace unrelated human SAM annotations.
            marker = dict(point_id=identity, confidence=score, supplied_mask=score is None,
                          point_reference=os.path.relpath(reference['_reference_path'], path.parent))
            if path.exists() and not json.loads(path.read_text()).get('category_point_reference'):
                raise ValueError(f'Refusing to replace a human SAM reference: {path}')
            self._save_object_reference(path, video, ref, marker)
            result = self._process_mask_with_retry(video, ref, roi_id=roi, force=force,
                                                  progress=progress, cancel=cancel)
            if result.get('memory_retries'):
                job.setdefault('sam_memory_retries', []).extend(
                    dict(point_id=identity, **attempt) for attempt in result['memory_retries'])
            folder = Path(result['output'])
            geometry = folder/'geometry'/f"track_{roi if self.sam_backend == 'sam21' else object_id}.csv"
            if not geometry.is_file():
                raise ValueError(f'SAM export lacks object {object_id} geometry: {folder}')
            job['masks'].append((identity, geometry, folder))

    def _process_mask_with_retry(self, video, reference, *, roi_id, force, progress, cancel):
        """Retry only SAM3.1 memory failures, retaining the successful lower policy."""
        from video_annotation.mask_tracking.memory import MemoryLimitError, is_allocation_error
        retries = []
        while True:
            check_cancel(cancel)
            processor = self._sam()
            options = dict(getattr(processor, 'options', {}) or {})
            try:
                result = processor.process(video, reference, roi_id=roi_id, force=force,
                                           progress=progress, cancel=cancel)
            except (MemoryLimitError, MemoryError, RuntimeError) as error:
                torch = getattr(getattr(processor, 'tracker', None), '_torch', None)
                if (self.sam_backend != 'sam31' or not options or
                        not (isinstance(error, MemoryLimitError) or is_allocation_error(error, torch))):
                    raise
                frames, device = options['temporal_window_frames'], options['state_device']
                if not frames:
                    following = (1024, device)
                elif frames > (128 if device == 'cuda' else 64):
                    following = (max(128 if device == 'cuda' else 64, frames//2), device)
                elif device == 'cuda':
                    following = (frames, 'cpu')
                else:
                    raise  # Bounded retries exhausted; ordinary per-item isolation handles it.
                failed = dict(temporal_window_frames=frames, state_device=device)
                retry = dict(temporal_window_frames=following[0], state_device=following[1])
                retries.append(dict(failed_options=failed, retry_options=retry,
                                    error=f'{type(error).__name__}: {error}'))
                self.close()  # Drop failed native state/weights before a new processor.
                self.sam_options = {**options, **retry, 'objects_per_pass': 1}
                if progress:
                    progress(f'SAM3.1 memory retry: {video.name} / {roi_id}; '
                             f'{frames or "full"} frames/{device} -> '
                             f'{following[0]} frames/{following[1]}; {error}')
                continue
            if retries:
                result = {**result, 'memory_retries': retries}
            return result

    @staticmethod
    def _save_object_reference(path, video, reference, marker):
        import cv2
        mask = np.asarray(reference['prompt']['mask'], bool)
        digest = hashlib.sha256(mask.tobytes()).hexdigest()
        asset = path.parent/f'mask_{digest[:20]}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        if not asset.exists():
            pending = asset.with_name('.'+asset.stem+'.partial.png')
            if not cv2.imwrite(str(pending), mask.astype(np.uint8)*255):
                raise OSError('Could not save category object mask')
            pending.replace(asset)
        stored = deepcopy({key: value for key, value in reference.items() if not key.startswith('_')})
        stored['source'] = os.path.relpath(video, path.parent)
        stored['prompt']['mask'] = asset.name
        stored['category_point_reference'] = marker
        require_no_output_references(stored)
        archive_files([path], video_key(video).as_posix(), category='rgb_masks')
        pending = path.with_name('.reference.partial.json')
        write_json(pending, stored)
        pending.replace(path)
        reference['prompt']['mask'] = str(asset)

    def _merge(self, job, *, cancel):
        """Compose existing streams, preserving measured pose and lifetime bounds."""
        video, reference = job['video'], job['reference']
        public_output = self.paths_for(video)['tracks']
        output = self.native_paths_for(video, 'composed')['tracks']
        output.parent.mkdir(parents=True, exist_ok=True)
        source = probe_video(video)[0]
        labels = dict(zip(reference['point_ids'], reference['point_labels']))
        from .lifecycle import resolve_point_modes
        streams, ids, ends, starts, native, modes = [], [], {}, {}, [], {}
        with ExitStack() as stack:
            for bucket, path in job['exports']:
                metadata = json.loads(path.with_suffix('.json').read_text())
                streams.append((bucket, csv.DictReader(stack.enter_context(path.open(newline='')))))
                ids.extend(metadata['point_ids'])
                ends.update(metadata['track_policy']['point_end_frames'])
                modes.update(resolve_point_modes(metadata, backend={'planar':'klt-template', 'physical':'tapnextpp'}[bucket]))
                starts.update(zip(metadata['point_ids'], metadata.get('query_frames',
                                    [metadata['query_frame']]*len(metadata['point_ids']))))
                native.append(dict(execution_bucket=bucket,
                    backend={'planar':'klt-template', 'physical':'tapnextpp'}[bucket],
                    categories=sorted({labels[identity]['category'] for identity in metadata['point_ids']}),
                    point_ids=metadata['point_ids'], tracks=os.path.relpath(path, output.parent),
                    sha256=file_digest(path)))
            for identity, path, folder in job['masks']:
                native.append(dict(category='object_center', point_id=identity,
                                   backend=self.sam_backend, masks=os.path.relpath(folder, output.parent),
                                   geometry_sha256=file_digest(path)))
                ids.append(identity)
                modes[str(identity)] = 'bounded'
                original_index = reference['point_ids'].index(identity)
                starts[identity] = reference['point_frames'][original_index]
                held = reference['points_xy'][original_index]
                def centers(reader, identity=identity, held=held):
                    from .lifecycle import TrackLifecycle
                    lifecycle = TrackLifecycle([identity], source['fps'], self.reacquire_seconds)
                    # The native mask export is a consecutive source-frame stream.
                    for row in reader:
                        frame, good = int(row['frame']), row['valid'] == '1'
                        valid = bool(lifecycle.step(frame, [good])[0])
                        if valid:
                            held = [float(row['center_x']), float(row['center_y'])]
                        yield dict(frame=frame, point_id=identity, x=held[0], y=held[1],
                                   visible=int(valid), quality_score=1. if valid else -1.,
                                   **{field: row.get(field) if good else None
                                      for field in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h')})
                    ends[str(identity)] = lifecycle.metadata()['point_end_frames'][str(identity)]
                streams.append(('object_center', centers(csv.DictReader(stack.enter_context(path.open(newline=''))))))
            if len(set(ids)) != len(ids):
                raise ValueError('Category exports contain duplicate point IDs')
            ids = [identity for identity in reference['point_ids'] if identity in ids]
            first = min(starts.values())
            stop = source['number_of_frames']
            if self.point_processor.max_frames is not None:
                stop = min(stop, first+self.point_processor.max_frames)
            from .regions import persist_patch_masks
            indices = [reference['point_ids'].index(identity) for identity in ids]
            supports = persist_patch_masks([reference['patches'][index] for index in indices],
                [reference['points_xy'][index] for index in indices], (reference['width'], reference['height']),
                video, base=Path(reference['_reference_path']).parent, reference_file=output)
            fields = ['frame', 'point_id', 'x', 'y', 'visible', 'quality_score', *POSE_COLUMNS,
                      'raw_x', 'raw_y', 'center_smoothed', 'category', 'backend',
                      'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']
            for _, stream in streams:
                for field in getattr(stream, 'fieldnames', ()):
                    if field not in fields:
                        fields.append(field)
            temporary = output.with_name('.points-'+uuid4().hex+'.csv')
            try:
                def rows(category, reader):
                    backend = dict(planar='klt-template', physical='tapnextpp', object_center=self.sam_backend)[category]
                    for row in reader:
                        row = dict(row)
                        if row.get('visibility_logit') not in (None, ''):
                            # Keep native TAP confidence independent of the
                            # signed composed validity score (e.g. out of view).
                            magnitude = max(abs(float(row['visibility_logit'])), 1e-12)
                            row['quality_score'] = magnitude if str(row['visible']) == '1' else -magnitude
                        row.update(category=labels[int(row['point_id'])]['category'], backend=backend)
                        yield row
                with temporary.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fields, extrasaction='ignore')
                    writer.writeheader()
                    observed_ends = {str(identity): None for identity in ids}
                    stored_ends = {str(identity): None for identity in ids}
                    for row in heapq.merge(*(rows(category, reader) for category, reader in streams),
                                          key=lambda item: (int(item['frame']), int(item['point_id']))):
                        check_cancel(cancel)
                        if int(row['frame']) < stop:
                            writer.writerow(row)
                            stored_ends[str(row['point_id'])] = int(row['frame'])
                            if str(row['visible']) == '1':
                                observed_ends[str(row['point_id'])] = int(row['frame'])
                ends = observed_ends
                stored_ends = {identity: end if modes[identity] == 'retain_native' else ends[identity]
                               for identity, end in stored_ends.items()}
                from .lifecycle import trim_terminal_rows
                count, _, _ = trim_terminal_rows(temporary, stored_ends)
                policy = dict(version=1, reacquire_seconds=self.reacquire_seconds,
                    source_fps=source['fps'], trimmed_terminal_rows=True, point_modes=modes,
                    point_end_frames={str(identity): ends[str(identity)] for identity in ids},
                    point_start_frames={str(identity): starts[identity] for identity in ids})
                if 'retain_native' in modes.values():
                    policy.update(version=2, point_storage_end_frames=stored_ends)
                metadata = dict(schema_version=1, kind='rgb_point_tracks', tracker='categorized',
                    tracks=output.name, source_video=os.path.relpath(video, output.parent),
                    coordinate_space=DISPLAY_COORDINATE_SPACE, video_geometry_version=VIDEO_GEOMETRY_VERSION,
                    display_rotation_degrees=display_rotation(source), source_metadata_fps=source['fps'],
                    source_size_px=[source['width'], source['height']],
                    source_file_stat=[video.stat().st_size, video.stat().st_mtime_ns],
                    query_frame=first, frames=stop-first, point_ids=ids,
                    query_frames=[starts[identity] for identity in ids],
                    query_points_xy=[reference['points_xy'][reference['point_ids'].index(identity)] for identity in ids],
                    query_patches=supports,
                    point_labels=[labels[identity] for identity in ids], tracks_bytes=temporary.stat().st_size,
                    tracks_sha256=file_digest(temporary),
                    point_rows=count, score_column='quality_score', score_kind='per-model validity; not calibrated across models',
                    visibility='native model validity and source-time lifetime policy; object centers require nonempty SAM masks',
                    category_tracking=dict(categories=self.categories, sam_backend=self.sam_backend,
                        min_sam_score=self.min_sam_score, object_center='tight mask bbox center',
                        skipped_points=job['skipped'], failures=job['failures'],
                        status='partial' if job['failures'] or any(item['reason'].startswith('Pending')
                            for item in job['skipped']) else 'complete'), category_exports=native,
                    track_policy=policy)
                require_no_output_references(metadata)
                sidecar = output.with_suffix('.json')
                pending = temporary.with_suffix('.json')
                write_json(pending, metadata)
                check_cancel(cancel)
                archive_files([output, sidecar], video_key(video).as_posix())
                temporary.replace(output)
                pending.replace(sidecar)
            finally:
                temporary.unlink(missing_ok=True)
                temporary.with_suffix('.json').unlink(missing_ok=True)
        from .track_json import export_tracks_json
        archive_files([public_output], video_key(video).as_posix())
        export_tracks_json(output, public_output, mask_sources=job['masks'])
        return dict(output=str(public_output), video=str(video), point_ids=ids,
                    skipped_points=job['skipped'], category_exports=native)
