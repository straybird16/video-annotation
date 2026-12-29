"""Stream saved point trajectories into portable H.264 MP4 sanity previews."""
import csv
import hashlib
import itertools
from collections import deque
import json
from pathlib import Path
import warnings
from uuid import uuid4

import cv2
import numpy as np

from video_annotation.common.video import H264Writer
from video_annotation.common.video import probe_video
from .tapnextpp import contained_path, video_frames, write_json
from .workflow import archive_files, check_cancel
from .video_geometry import DISPLAY_COORDINATE_SPACE, VIDEO_GEOMETRY_VERSION, display_rotation


RENDER_VERSION = 8


def _stored_point_groups(tracks):
    from .track_json import materialize_tracks
    tracks = materialize_tracks(tracks)
    with Path(tracks).open(newline="") as f:
        reader = csv.DictReader(f)
        for frame, group in itertools.groupby(reader, lambda r: int(r["frame"])):
            points = {}
            for row in group:
                identity = int(row["point_id"])
                column = "quality_score" if "quality_score" in row else "visibility_logit"
                values = np.array([float(row["x"]), float(row["y"]), float(row[column])])
                if identity in points or not np.isfinite(values).all() or row["visible"] not in ("0", "1"):
                    raise ValueError(f"invalid or duplicate point row at frame {frame}")
                if column == "quality_score" and (values[2] > 0) != (row["visible"] == "1"):
                    raise ValueError(f"point quality sign disagrees with validity at frame {frame}")
                points[identity] = (values[:2], row["visible"] == "1")
            yield frame, points


def point_groups(tracks, ids, metadata=None):
    """Read dense files strictly; expand only explicitly declared terminated tails."""
    rows = iter(_stored_point_groups(tracks))
    policy = (metadata or {}).get('track_policy', {})
    if policy.get('version') not in (1, 2) or policy.get('trimmed_terminal_rows') is not True:
        for frame, points in rows:
            if set(points) != set(ids):
                raise ValueError(f'missing or unexpected point IDs at frame {frame}')
            yield frame, points
        return
    start, count = metadata['query_frame'], metadata['frames']
    ends = policy.get('point_end_frames', {})
    from .lifecycle import storage_end_frames
    stored_ends = storage_end_frames(policy)
    query_frames = metadata.get('query_frames', [start] * len(ids))
    if (len(query_frames) != len(ids) or any(isinstance(value, bool) or not isinstance(value, int) or
            not start <= value < start+count for value in query_frames)):
        raise ValueError('Invalid per-point query frames')
    starts = dict(zip(ids, query_frames))
    if (set(ends) != set(map(str, ids)) or
            any(end is not None and (isinstance(end, bool) or not isinstance(end, int) or
                                     not starts[int(identity)] <= end < start + count) for identity, end in ends.items())):
        raise ValueError('Invalid declared point termination bounds')
    if (set(stored_ends) != set(map(str, ids)) or any(end is not None and
            (isinstance(end, bool) or not isinstance(end, int) or not starts[int(identity)] <= end < start+count)
            for identity, end in stored_ends.items()) or any(end is not None and
            (stored_ends[identity] is None or end > stored_ends[identity]) for identity, end in ends.items())):
        raise ValueError('Invalid declared point storage bounds')
    queries = np.asarray(metadata.get('query_points_xy'), float)
    if not ids and queries.size == 0:
        queries = queries.reshape(0, 2)
    if queries.shape != (len(ids), 2) or not np.isfinite(queries).all():
        raise ValueError('Terminated point tracks need finite saved query coordinates')
    held = {identity: xy.copy() for identity, xy in zip(ids, queries)}
    pending = next(rows, None)
    for frame in range(start, start + count):
        if pending is not None and pending[0] < frame:
            raise ValueError('Point rows must follow consecutive source frame order')
        points = pending[1] if pending is not None and pending[0] == frame else {}
        active = {identity for identity in ids if stored_ends[str(identity)] is not None and starts[identity] <= frame <= stored_ends[str(identity)]}
        if set(points) != active:
            raise ValueError(f'Point rows disagree with declared termination bounds at frame {frame}')
        if any(frame == ends[str(identity)] and not value[1] for identity, value in points.items()):
            raise ValueError('Declared point termination endpoint must be visible')
        held.update({identity: value[0] for identity, value in points.items()})
        yield frame, {identity: points.get(identity, (held[identity].copy(), False)) for identity in ids}
        if pending is not None and pending[0] == frame:
            pending = next(rows, None)
    if pending is not None:
        raise ValueError('Point rows extend beyond the declared source interval')


def draw_points(frame, points, source_frame, status_label=None, *, show_invalid=False):
    """Draw native coordinates; invalid markers are diagnostic-only opt-in."""
    result = frame.copy()
    palette = [(0, 220, 255), (255, 180, 0), (80, 255, 80), (255, 80, 255), (80, 150, 255)]
    h, w = result.shape[:2]
    for identity, (xy, visible) in sorted(points.items()):
        if not visible and not show_invalid:
            continue
        x, y = np.rint(xy).astype(int)
        if not (0 <= x < w and 0 <= y < h):
            continue
        color = palette[identity % len(palette)] if visible else (150, 150, 150)
        cv2.circle(result, (x, y), 5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(result, (x, y), 4, color, -1 if visible else 1, cv2.LINE_AA)
        label = str(identity) + (" ?" if not visible else "")
        cv2.putText(result, label, (x + 7, max(14, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, label, (x + 7, max(14, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, color, 1, cv2.LINE_AA)
    cv2.putText(result, f"Source frame {source_frame}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(result, f"Source frame {source_frame}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (255, 255, 255), 1, cv2.LINE_AA)
    if status_label:
        cv2.putText(result, status_label, (8, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, status_label, (8, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 255, 255), 1, cv2.LINE_AA)
    return result


PALETTE = [(0, 220, 255), (255, 180, 0), (80, 255, 80), (255, 80, 255), (80, 150, 255)]
CATEGORY_VIEWS = ('planar', 'physical', 'objects', 'combined')


def _point_categories(metadata):
    labels = metadata.get('point_labels') or [{} for _ in metadata['point_ids']]
    if len(labels) != len(metadata['point_ids']):
        raise ValueError('Point categories must align with track IDs')
    return {identity: label.get('category', 'unassigned')
            for identity, label in zip(metadata['point_ids'], labels)}


def _view_paths(output, categorized, options):
    if not categorized or not options['category_videos']:
        return {'combined': output}
    return {view: output if view == 'combined' else output.with_name(f'{output.stem}.{view}.mp4')
            for view in CATEGORY_VIEWS}


def _object_box_groups(tracks, identities, *, with_geometry=False):
    """Prefer saved geometry; legacy mask references use the shared mask reader."""
    from ..common.saved_masks import SavedMasks
    readers = {}
    with tracks.open(newline='') as stream:
        for frame, rows in itertools.groupby(csv.DictReader(stream), lambda row: int(row['frame'])):
            boxes = {}
            for row in rows:
                identity = int(row['point_id'])
                if identity not in identities or row['visible'] != '1':
                    continue
                try:
                    box = np.array([float(row.get('bbox_'+axis, '')) for axis in ('x', 'y', 'w', 'h')])
                except (TypeError, ValueError):
                    box = np.full(4, np.nan)
                if np.isfinite(box).all() and min(box[2:]) > 0:
                    kind = row.get('geometry_type') or ('mask' if row.get('mask') else 'box')
                    boxes[identity] = (box, kind) if with_geometry else box
                    continue
                if row.get('mask'):
                    reference = json.loads(row['mask'])
                    path = contained_path(tracks.parent/reference['path'], 'data')
                    object_id = reference.get('roi_id') if reference['format'] == 'sam2' else reference['object_id']
                    key = (path.parent, reference['format'], object_id)
                    if key not in readers:
                        readers[key] = SavedMasks(path.parent, format=reference['format'], object_id=object_id)
                    mask = readers[key].load(frame)
                    if mask is not None and np.asarray(mask, bool).any():
                        box = np.array(cv2.boundingRect(np.asarray(mask, np.uint8)), float)
                        boxes[identity] = (box, 'mask') if with_geometry else box
            yield frame, boxes


def _draw_physical(image, points, ratio, options):
    if not points:
        return
    ink = image.copy()
    for identity, (xy, visible) in points.items():
        if not visible:
            continue
        x, y = np.rint(np.asarray(xy)*ratio).astype(int)
        color = PALETTE[identity % len(PALETTE)]
        cv2.circle(ink, (x, y), options['physical_point_radius'], color, -1, cv2.LINE_AA)
        cv2.putText(ink, str(identity), (x+4, max(12, y-4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(ink, str(identity), (x+4, max(12, y-4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .4, color, 1, cv2.LINE_AA)
    cv2.addWeighted(ink, options['physical_point_alpha'], image,
                    1-options['physical_point_alpha'], 0, dst=image)


def _draw_objects(image, boxes, ratio, options):
    if not boxes:
        return
    ink = image.copy()
    for identity, box in boxes.items():
        x, y, w, h = np.asarray(box)*ratio
        start = (max(0, round(x)), max(0, round(y)))
        stop = (min(image.shape[1]-1, round(x+w)-1), min(image.shape[0]-1, round(y+h)-1))
        if stop[0] < start[0] or stop[1] < start[1]:
            continue
        color = PALETTE[identity % len(PALETTE)]
        cv2.rectangle(ink, start, stop, color, options['object_line_width'], cv2.LINE_AA)
        label = (start[0]+3, max(12, start[1]-4))
        cv2.putText(ink, str(identity), label, cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(ink, str(identity), label, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
    cv2.addWeighted(ink, options['object_alpha'], image, 1-options['object_alpha'], 0, dst=image)

def render_tracks(tracks, output, *, fps=120., max_width=1280, force=False,
                  cancel=None, progress=None, render_options=None, reacquire_seconds=None):
    from .lifecycle import TrackLifecycle, resolve_point_modes
    from .render_options import normalize_render_options
    options = normalize_render_options(render_options)
    from .track_json import materialize_tracks
    public_tracks = contained_path(tracks, "data")
    tracks = materialize_tracks(public_tracks)
    output = contained_path(output, "outputs")
    if output.suffix.lower() != ".mp4":
        raise ValueError("overlay output must be a portable .mp4 file")
    metadata = json.loads(tracks.with_suffix(".json").read_text())
    video = contained_path(tracks.parent / metadata["source_video"], "data")
    source = probe_video(video)[0]
    motion_model = metadata.get("algorithm", {}).get("config", {}).get("motion_model", "similarity")
    categories = _point_categories(metadata)
    categorized = any(value in ('planar', 'physical', 'object_center') for value in categories.values())
    outputs = _view_paths(output, categorized, options)
    rotation = display_rotation(source)
    if rotation and metadata.get("coordinate_space") != DISPLAY_COORDINATE_SPACE:
        raise ValueError("legacy tracks for a rotated video lack displayed-coordinate provenance; regenerate them from reviewed point references")
    if metadata.get("coordinate_space") == DISPLAY_COORDINATE_SPACE and display_rotation(metadata) != rotation:
        raise ValueError("video display rotation changed since tracking; regenerate the tracks")
    if "source_size_px" in metadata and metadata["source_size_px"] != [source["width"], source["height"]]:
        raise ValueError("source dimensions changed since tracking; use the tracked original video")
    if "source_file_stat" in metadata and metadata["source_file_stat"] != [video.stat().st_size, video.stat().st_mtime_ns]:
        raise ValueError("source file changed since tracking; restore the original file or regenerate tracks")
    identity_verified = "source_size_px" in metadata and "source_file_stat" in metadata
    if not identity_verified:
        warnings.warn("legacy track metadata lacks source size/file identity; verify that this is the original tracked video", stacklevel=2)
    fps = source["fps"] if fps is None else fps
    if not np.isfinite(fps) or fps <= 0 or max_width < 1:
        raise ValueError("overlay FPS and maximum width must be positive")
    if reacquire_seconds is None:
        reacquire_seconds = metadata.get('track_policy', {}).get('reacquire_seconds', .5)
    lifecycle = TrackLifecycle(metadata['point_ids'], source['fps'], reacquire_seconds,
                               start_frames=metadata.get('query_frames'), point_modes=resolve_point_modes(metadata))
    manual_anchors = (metadata.get('manual_edits') or metadata.get('qa_anchor_provenance', {})).get('anchors', {})
    resets = {}
    for identity, anchors in manual_anchors.items():
        for anchor in anchors:
            if anchor.get('visible') is True:
                resets.setdefault(anchor['frame'], []).append(int(identity))
    signature = hashlib.sha256(json.dumps({"version": VIDEO_GEOMETRY_VERSION, "render_version": RENDER_VERSION,
        "tracks": [tracks.stat().st_size, tracks.stat().st_mtime_ns],
        "metadata": metadata, "source": [video.stat().st_size, video.stat().st_mtime_ns],
        "fps": fps, "max_width": max_width, 'render_options': options,
        'reacquire_seconds': lifecycle.seconds}, sort_keys=True).encode()).hexdigest()
    cached = {}
    if not force:
        for view, path in outputs.items():
            sidecar = path.with_suffix('.json')
            if path.is_file() and sidecar.is_file():
                previous = json.loads(sidecar.read_text())
                if (previous.get('input_signature') == signature and previous.get('view') == view
                        and previous.get('output_bytes') == path.stat().st_size):
                    cached[view] = {**previous, 'reused': True}
        if len(cached) == len(outputs):
            return {**cached['combined'], 'views': cached}
    check_cancel(cancel)
    start, expected, ids = metadata["query_frame"], metadata["frames"], metadata["point_ids"]
    if (not isinstance(start, int) or not isinstance(expected, int) or start < 0 or expected < 1
            or start + expected > source["number_of_frames"] or not ids or len(set(ids)) != len(ids)):
        raise ValueError("track metadata has an invalid source frame range or point IDs")
    total_frames = expected
    if options['max_frames'] is not None:
        expected = min(expected, options['max_frames'])
    w, h = source["width"], source["height"]
    ratio = 1. if options['source_resolution'] else min(1., max_width / w)
    dw, dh = max(1, round(w * ratio)), max(1, round(h * ratio))
    size = (dw + dw % 2, dh + dh % 2)
    pose_data = None
    if options['show_pose'] and metadata.get('coordinate_space') == DISPLAY_COORDINATE_SPACE:
        with tracks.open(newline='') as stream:
            columns = set(csv.DictReader(stream).fieldnames or ())
        if columns & {'warp_h00', 'h00', 'scale', 'similarity_scale', 'rotation_degrees'}:
            from .track_pose import read_point_pose_tracks
            pose_data = read_point_pose_tracks(tracks, video=video, source=source,
                                               reacquire_seconds=lifecycle.seconds)
    if pose_data is not None:
        from ..pose.overlay import draw_point_pose_rows
        # Review uses geometry plus existing point IDs, avoiding duplicate labels.
        pose_options = dict(options, pose_labels=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = {view: path.with_name(f'.{path.stem}.{uuid4().hex}.mp4') for view, path in outputs.items()}
    writers, processed = {}, 0
    object_ids = set(ids) if metadata.get('tracker') == 'ostrack' or metadata.get('object_geometry') == 'axis-aligned box' else {identity for identity, category in categories.items() if category == 'object_center'}
    box_rows = iter(_object_box_groups(tracks, object_ids)) if object_ids else iter(())
    next_boxes = next(box_rows, None)
    try:
        for view, path in temporary.items():
            writers[view] = H264Writer(path, size, fps, crf=options['crf'], preset=options['preset'],
                                       fast_decode=options['fast_decode'])
        groups = iter(point_groups(tracks, ids, metadata))
        trails = {identity: deque(maxlen=options['trail_length']) for identity in ids} if options['trails'] else {}
        for offset, frame in enumerate(video_frames(video, start, expected, source=source)):
            check_cancel(cancel)
            row = next(groups, None)
            if row is None or row[0] != start + offset:
                raise ValueError('point frames must be consecutive and match source frame IDs')
            if frame.shape[:2] != (h, w):
                raise ValueError('decoded source dimensions differ from track metadata')
            accepted = lifecycle.step(row[0], [row[1][identity][1] and
                0 <= row[1][identity][0][0] < w and 0 <= row[1][identity][0][1] < h
                for identity in ids], resets.get(row[0], ()))
            points = {identity: (row[1][identity][0], bool(valid)) for identity, valid in zip(ids, accepted)}
            while next_boxes is not None and next_boxes[0] < row[0]:
                next_boxes = next(box_rows, None)
            boxes = next_boxes[1] if next_boxes is not None and next_boxes[0] == row[0] else {}
            boxes = {identity: box for identity, box in boxes.items() if points[identity][1]}
            if trails:
                for identity, (xy, visible) in points.items():
                    if not visible:
                        trails[identity].clear()
                    elif identity not in object_ids:
                        trails[identity].append(np.rint(xy).astype(np.int32))
            for view, writer in writers.items():
                chosen = {identity: point for identity, point in points.items()
                          if view == 'combined' or categories[identity] == ('object_center' if view == 'objects' else view)}
                base = frame
                if trails:
                    base = frame.copy()
                    for identity in chosen:
                        trail = trails[identity]
                        if len(trail) > 1:
                            cv2.polylines(base, [np.array(trail)], False, PALETTE[identity % len(PALETTE)], 1, cv2.LINE_AA)
                ordinary = {identity: point for identity, point in chosen.items()
                            if categories[identity] not in ('physical', 'object_center') and identity not in object_ids}
                valid = sum(point[1] for point in chosen.values())
                if categorized or metadata.get('tracker', 'tapnextpp') != 'tapnextpp':
                    label = view if categorized else metadata['tracker'] + (f'/{motion_model}' if motion_model != 'similarity' else '')
                    status = f'{label}: {valid}/{len(chosen)} valid'
                    if not chosen:
                        status = f'{label}: no saved predictions'
                    image = draw_points(base, ordinary, row[0], status)
                else:
                    image = draw_points(base, ordinary, row[0])
                if (dw, dh) != (w, h):
                    image = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA)
                if pose_data is not None:
                    poses = {identity: pose for identity, pose in pose_data['rows_by_frame'][row[0]].items()
                             if identity in ordinary and ordinary[identity][1]}
                    draw_point_pose_rows(image, poses, row[0], supports=pose_data['supports'],
                                         source_size=(w, h), render_options=pose_options)
                _draw_physical(image, {identity: point for identity, point in chosen.items()
                                      if categories[identity] == 'physical' and identity not in object_ids}, ratio, options)
                _draw_objects(image, {identity: box for identity, box in boxes.items() if identity in chosen}, ratio, options)
                image = cv2.copyMakeBorder(image, 0, size[1]-dh, 0, size[0]-dw,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
                writer.write(image)
            processed += 1
            if progress and (processed % 30 == 0 or processed == expected):
                progress(f'Rendering {video.name} ({len(writers)} view(s)): {processed}/{expected} frames')
        if processed != expected or (expected == total_frames and next(groups, None) is not None):
            raise ValueError('point/source frame counts do not match track metadata')
        for writer in writers.values():
            writer.close()
        check_cancel(cancel)
        results = {}
        for view, path in outputs.items():
            sidecar = path.with_suffix('.json')
            archive_files([path, sidecar], output.parent.name)
            temporary[view].replace(path)
            result = dict(output=str(path), reused=False, frames=processed, view=view,
                source_frame_start=start, fps=fps, source=str(video), tracks=str(public_tracks),
                width=size[0], height=size[1], source_identity_verified=identity_verified,
                image_size_before_even_padding=[dw, dh],
                timing='CFR sanity preview: one source frame per output frame; FPS changes preview speed, not labels or alignment',
                codec='H.264 libx264', pixel_format='yuv420p', faststart=True,
                render_options=options, track_frames=total_frames, render_version=RENDER_VERSION,
                pose_overlay=pose_data is not None and view in ('combined', 'planar'),
                reacquire_seconds=lifecycle.seconds, output_bytes=path.stat().st_size, input_signature=signature)
            write_json(sidecar, result)
            results[view] = result
        return {**results['combined'], 'views': results}
    finally:
        import sys
        cleanup_error = None
        for view, path in temporary.items():
            try:
                if view in writers:
                    writers[view].close()
            except OSError as error:
                cleanup_error = error
            finally:
                path.unlink(missing_ok=True)
        if cleanup_error is not None and sys.exc_info()[0] is None:
            raise cleanup_error
