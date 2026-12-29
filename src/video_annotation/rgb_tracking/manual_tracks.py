"""GUI-independent sparse corrections of saved source-frame point tracks."""
from copy import deepcopy
import csv
import itertools
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np

from video_annotation.common.validation import require_no_output_references
from .annotations import sequence_id
from .render import point_groups
from .lifecycle import apply_lifecycle, validate_reacquire_seconds, resolve_point_modes, storage_end_frames
from .tapnextpp import contained_path, write_json
from .video_geometry import DISPLAY_COORDINATE_SPACE, VIDEO_GEOMETRY_VERSION, display_rotation
from .workflow import archive_files, file_digest


class TrackEdits:
    """Absolute manual anchors applied to an immutable original CSV.

    Interpolation uses actual source frame numbers. Invisible endpoints create
    invisible held-coordinate gaps, never a fabricated visible trajectory.
    """

    def __init__(self, tracks, reacquire_seconds=None):
        from .track_json import materialize_tracks
        self.public_input = contained_path(tracks, 'data')
        self.input_tracks = materialize_tracks(self.public_input)
        opened = self._metadata(self.input_tracks)
        self.opened_metadata = deepcopy(opened)
        self.has_saved_policy = 'reacquire_seconds' in opened.get('track_policy', {})
        stored_seconds = opened.get('track_policy', {}).get('reacquire_seconds', .5)
        self._saved_reacquire_seconds = validate_reacquire_seconds(stored_seconds)
        self.reacquire_seconds = validate_reacquire_seconds(stored_seconds if reacquire_seconds is None else reacquire_seconds)
        manual = opened.get("manual_edits")
        if manual is not None and (not isinstance(manual, dict) or not isinstance(manual.get("base_tracks"), str)):
            raise ValueError("manual export lacks original-track provenance")
        self.output = self.input_tracks if manual is not None else None
        self.tracks = (contained_path(self.input_tracks.parent/manual["base_tracks"], "data")
                       if manual is not None else self.input_tracks)
        if self.tracks.suffix.lower() != ".csv" or not self.tracks.is_file():
            raise ValueError("manual correction needs an existing point CSV")
        self.metadata = self._metadata(self.tracks)
        origin = self.metadata.get('json_source')
        self.public_tracks = ((self.tracks.parent/origin['path']).resolve() if origin else self.tracks)
        if manual is not None:
            self.output = self.public_input
        if self.metadata.get("manual_edits") is not None:
            raise ValueError("manual provenance must refer directly to the original tracks")
        self._base_digest = file_digest(self.tracks)
        self._metadata_digest = file_digest(self.tracks.with_suffix(".json"))
        if manual is not None and (manual.get("base_tracks_sha256") != self._base_digest or
                manual.get("base_metadata_sha256") != self._metadata_digest):
            raise ValueError("original tracks or their metadata changed since the manual export")
        if manual is not None and opened.get("tracks_sha256") != file_digest(self.input_tracks):
            raise ValueError("manual CSV changed outside the saved anchor edits")
        self.video = contained_path(self.tracks.parent/self.metadata["source_video"], "data")
        if not self.video.is_file():
            raise ValueError("the original source video is unavailable")
        self._source_stat = [self.video.stat().st_size, self.video.stat().st_mtime_ns]
        if self.metadata.get("source_file_stat", self._source_stat) != self._source_stat:
            raise ValueError("source video changed since tracking; restore the tracked original")
        size = self.metadata.get("source_size_px")
        if size is None:
            from video_annotation.common.video import probe_video
            source = probe_video(self.video)[0]
            size = [source["width"], source["height"]]
        if (len(size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in size)):
            raise ValueError("point metadata needs valid source pixel dimensions")
        self.width, self.height = size
        self.point_ids = list(self.metadata["point_ids"])
        self.query_frames = self.metadata.get('query_frames', [self.metadata['query_frame']]*len(self.point_ids))
        if len(self.query_frames) != len(self.point_ids):
            raise ValueError('One reference start frame is required per point')
        if (not self.point_ids or len(set(self.point_ids)) != len(self.point_ids) or
                any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.point_ids)):
            raise ValueError("point IDs must be unique nonnegative integers")
        groups = list(point_groups(self.tracks, self.point_ids, self.metadata))
        self.frames = np.array([frame for frame, _ in groups], np.int64)
        if (not len(self.frames) or self.frames[0] < 0 or np.any(np.diff(self.frames) != 1) or
                self.metadata.get("query_frame", int(self.frames[0])) != int(self.frames[0]) or
                self.metadata.get("frames", len(self.frames)) != len(self.frames)):
            raise ValueError("track rows must have consecutive original source frame IDs matching metadata")
        self.original_xy = np.array([[row[p][0] for p in self.point_ids] for _, row in groups], np.float64)
        self.original_visible = np.array([[row[p][1] for p in self.point_ids] for _, row in groups], bool)
        self.frames.setflags(write=False)
        self.original_xy.setflags(write=False)
        self.original_visible.setflags(write=False)
        self.source_fps = opened.get('track_policy', {}).get('source_fps') or self.metadata.get('source_metadata_fps')
        if self.source_fps is None:
            from video_annotation.common.video import probe_video
            self.source_fps = probe_video(self.video)[0]['fps']
        policy_source = opened if opened.get('track_policy', {}).get('point_modes') else self.metadata
        self.point_modes = resolve_point_modes(policy_source, self.point_ids)
        self.pose_gap_frames = (manual or {}).get('pose_gap_frames', 8)
        self.interpolation_gap_frames = (manual or {}).get('interpolation_gap_frames')
        self._refresh_original_lifecycle()
        self._point_index = {point: i for i, point in enumerate(self.point_ids)}
        self.anchors = {point: {} for point in self.point_ids}
        self.deleted_ids = set()
        self._undo = []
        self.tail = manual.get("tail", "keep") if manual is not None else "keep"
        self.join_frame = manual.get("join_frame") if manual is not None else None
        if manual is not None:
            for point, rows in manual.get("anchors", {}).items():
                for row in rows:
                    self.set_anchor(int(point), row["frame"], row["x"], row["y"], row["visible"])
            for point in manual.get("deleted_point_ids", []):
                self.delete_track(point)
        self._undo.clear()
        self._saved_anchors = deepcopy(self.anchors)
        self._saved_deleted_ids = self.deleted_ids.copy()
        self._saved_interpolation_gap_frames = self.interpolation_gap_frames
        self.preview(self.tail, self.join_frame)  # Validate restored tail settings.

    @staticmethod
    def _metadata(path):
        value = json.loads(path.with_suffix(".json").read_text())
        if not isinstance(value, dict) or value.get("kind") != "rgb_point_tracks":
            raise ValueError("manual correction needs rgb_point_tracks metadata")
        if value.get("coordinate_space") != DISPLAY_COORDINATE_SPACE:
            raise ValueError("manual correction requires displayed-video pixel coordinates")
        return value

    @property
    def dirty(self):
        return (self.anchors != self._saved_anchors or self.deleted_ids != self._saved_deleted_ids or
                self.reacquire_seconds != self._saved_reacquire_seconds or
                self.interpolation_gap_frames != self._saved_interpolation_gap_frames)

    @property
    def active_point_ids(self):
        return [point for point in self.point_ids if point not in self.deleted_ids]

    def _checkpoint(self):
        if self.metadata.get("review_version") == "smoothed":
            raise ValueError("Switch to Interpolated to edit anchors")
        self._undo.append((deepcopy(self.anchors), self.deleted_ids.copy()))

    def delete_track(self, point_id):
        """Remove a complete ID from the corrected copy; Undo restores it."""
        if point_id not in self._point_index:
            raise ValueError(f"unknown point ID: {point_id}")
        point_id, _ = self._location(point_id, self.query_frames[self._point_index[point_id]])
        if point_id not in self.deleted_ids:
            self._checkpoint()
            self.deleted_ids.add(point_id)

    def _refresh_original_lifecycle(self):
        inside = np.all((self.original_xy >= 0) & (self.original_xy < [self.width, self.height]), axis=-1)
        self.original_lifecycle_visible, _ = apply_lifecycle(self.frames, self.point_ids, self.original_xy,
            self.original_visible & inside, self.source_fps, self.reacquire_seconds,
            anchors=self.metadata.get("qa_anchor_provenance", {}).get("anchors"),
            start_frames=self.query_frames, point_modes=self.point_modes)
        self.original_lifecycle_visible.setflags(write=False)

    def set_reacquire_seconds(self, seconds):
        seconds = validate_reacquire_seconds(seconds)
        if seconds != self.reacquire_seconds:
            self.reacquire_seconds = seconds
            self._refresh_original_lifecycle()

    def _location(self, point_id, frame):
        if isinstance(point_id, bool) or not isinstance(point_id, (int, np.integer)) or point_id not in self._point_index:
            raise ValueError(f"unknown point ID: {point_id}")
        if (isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or
                frame < self.frames[0] or frame > self.frames[-1]):
            raise ValueError("anchor frame must be represented in the original track")
        if frame < self.query_frames[self._point_index[point_id]]:
            raise ValueError('An anchor cannot precede this point\'s reference frame')
        return int(point_id), int(frame)

    def set_anchor(self, point_id, frame, x, y, visible=True):
        point_id, frame = self._location(point_id, frame)
        if not isinstance(visible, (bool, np.bool_)):
            raise ValueError("anchor visibility must be boolean")
        xy = np.asarray([x, y], float)
        if not np.isfinite(xy).all() or not (0 <= xy[0] <= self.width-1 and 0 <= xy[1] <= self.height-1):
            raise ValueError(f"manual point must lie inside displayed frame {self.width}x{self.height}")
        value = float(xy[0]), float(xy[1]), bool(visible)
        if self.anchors[point_id].get(frame) != value:
            self._checkpoint()
            self.anchors[point_id][frame] = value

    def remove_anchor(self, point_id, frame):
        return bool(self.remove_anchors(point_id, [frame]))

    def remove_anchors(self, point_id, frames):
        """Remove existing anchors as one undoable edit; validate before changing."""
        locations = {self._location(point_id, frame) for frame in frames}
        selected = [(point, frame) for point, frame in locations if frame in self.anchors[point]]
        if selected:
            self._checkpoint()
            for point, frame in selected:
                del self.anchors[point][frame]
        return len(selected)

    def set_anchor_visibility(self, point_id, frames, visible):
        """Keep selected anchor coordinates and change visibility in one undo step."""
        if not isinstance(visible, (bool, np.bool_)):
            raise ValueError("anchor visibility must be boolean")
        locations = {self._location(point_id, frame) for frame in frames}
        if any(frame not in self.anchors[point] for point, frame in locations):
            raise ValueError("select existing manual anchors to change their visibility")
        selected = [(point, frame) for point, frame in locations if self.anchors[point][frame][2] != visible]
        if selected:
            self._checkpoint()
            for point, frame in selected:
                x, y, _ = self.anchors[point][frame]
                self.anchors[point][frame] = x, y, bool(visible)
        return len(selected)

    def undo(self):
        if not self._undo:
            return False
        self.anchors, self.deleted_ids = self._undo.pop()
        return True

    def preview(self, tail="keep", join_frame=None):
        gap = self.interpolation_gap_frames
        if gap is not None and (isinstance(gap, bool) or not isinstance(gap, int) or not 1 <= gap <= 16):
            raise ValueError('Center interpolation gap must be an integer in [1,16] source frames')
        if tail not in ("keep", "stop", "next"):
            raise ValueError("tail must be keep, stop or next")
        if join_frame is not None and (isinstance(join_frame, bool) or not isinstance(join_frame, (int, np.integer))):
            raise ValueError("join_frame must be an original source frame number")
        xy, visible = self.original_xy.copy(), self.original_visible.copy()
        labels = np.full(visible.shape, "original", dtype="<U12")
        notices = []

        def interval(point, first, start, last, end):
            selected = (self.frames > first) & (self.frames < last)
            if start[2] and end[2]:
                if gap is not None and last-first > gap:
                    return  # Disjoint QA repairs retain intervening original rows.
                weight = (self.frames[selected]-first)/(last-first)
                xy[selected, point] = np.asarray(start[:2]) + weight[:, None]*(np.asarray(end[:2])-start[:2])
                visible[selected, point], labels[selected, point] = True, "interpolated"
            else:
                xy[selected, point] = start[:2]
                visible[selected, point], labels[selected, point] = False, "terminated"

        for identity, anchors in self.anchors.items():
            if not anchors or identity in self.deleted_ids:
                continue
            point = self._point_index[identity]
            ordered = sorted(anchors.items())
            # A final occluded anchor in Stop mode is an exclusive cutoff,
            # not evidence that the preceding original interval was invisible.
            cutoff = tail == "stop" and not ordered[-1][1][2]
            interpolated = ordered[:-1] if cutoff else ordered
            for (first, start), (last, end) in zip(interpolated, interpolated[1:]):
                interval(point, first, start, last, end)
            last, value = ordered[-1]
            if tail == "stop":
                selected = self.frames > last
                xy[selected, point], visible[selected, point], labels[selected, point] = value[:2], False, "terminated"
            elif tail == "next":
                candidates = np.flatnonzero((self.frames > last) & self.original_visible[:, point])
                if join_frame is not None:
                    candidates = candidates[self.frames[candidates] == join_frame]
                    if not len(candidates):
                        raise ValueError(f"join frame must be later than point {identity}'s last anchor and originally valid")
                if len(candidates):
                    index = candidates[0]
                    interval(point, last, value, int(self.frames[index]), (*self.original_xy[index, point], True))
                elif last < self.frames[-1]:
                    notices.append(f"Point {identity}: no valid original join; later original rows retained")
            for frame, value in ordered:
                index = int(frame-self.frames[0])
                xy[index, point], visible[index, point], labels[index, point] = value[:2], value[2], "manual"
        inside = np.all((xy >= 0) & (xy < [self.width, self.height]), axis=-1)
        for identity in self.deleted_ids:
            visible[:, self._point_index[identity]] = False
            labels[:, self._point_index[identity]] = "deleted"
        accepted, self.track_policy = apply_lifecycle(self.frames, self.point_ids, xy,
            visible & inside, self.source_fps, self.reacquire_seconds,
            self.metadata.get("qa_anchor_provenance", {}).get("anchors") if self.metadata.get("review_version") == "smoothed" else self.anchors,
            start_frames=self.query_frames, point_modes=self.point_modes)
        # Retain declared original endings; a full logical video range is not
        # evidence that the native tracker produced rows after its cutoff.
        # Explicit manual anchors may extend the corrected track independently.
        original_ends = storage_end_frames(self.metadata.get('track_policy', {}))
        for identity in self.point_ids:
            key = str(identity)
            if key not in original_ends:
                continue
            ends = [end for end in (original_ends[key], max(self.anchors[identity], default=None)) if end is not None]
            limit = max(ends) if ends else None
            stored = self.track_policy.setdefault('point_storage_end_frames', dict(self.track_policy['point_end_frames']))
            current = stored[key]
            stored[key] = min(current, limit) if current is not None and limit is not None else None
        if tail == 'stop' and 'point_storage_end_frames' in self.track_policy:
            for identity, anchors in self.anchors.items():
                if anchors:
                    last = max(anchors)
                    cutoff = last if anchors[last][2] else last-1
                    end = self.track_policy['point_storage_end_frames'][str(identity)]
                    self.track_policy['point_storage_end_frames'][str(identity)] = (
                        min(end, cutoff) if end is not None else None)
        labels[visible & ~accepted] = 'terminated'
        self.status = "; ".join(notices)
        return xy, accepted, labels

    def _write_rows(self, pending, xy, visible, labels, *, mask_dirs=None):
        """Keep raw pose columns on unchanged rows, streaming one frame at a time."""
        from .track_pose import POSE_FIELDS
        from .workflow import POSE_COLUMNS
        from .qa_pose import PoseCorrections, QA_POSE_FIELDS
        poses = PoseCorrections(self, xy, visible, labels)
        mask_source, mask_target = mask_dirs or (self.tracks.parent, pending.parent)
        cleared = set(POSE_FIELDS) | set(POSE_COLUMNS) | {f'h{r}{c}' for r in range(3) for c in range(3)}
        cleared.update(QA_POSE_FIELDS)
        cleared.update(('similarity_scale', 'circle_scale', 'bbox_scale', 'circle_radius'))
        cleared.difference_update(('pose_reference_frame', 'pose_reference_x', 'pose_reference_y'))
        flags = ('pose_valid', 'rotation_valid', 'scale_valid', 'homography_valid', 'fit_valid',
                 'rotation_fit_valid', 'center_scale_interpolated', 'rotation_interpolated')
        with self.tracks.open(newline="") as source, pending.open("w", newline="") as target:
            reader = csv.DictReader(source)
            has_pose = any(key.startswith('warp_h') or key in ('pose_valid', 'homography_valid') for key in reader.fieldnames)
            fields = list(dict.fromkeys([*reader.fieldnames, "quality_score", "manual_origin",
                                        'qa_unsmoothed_x', 'qa_unsmoothed_y',
                                        *((*POSE_FIELDS, *QA_POSE_FIELDS) if has_pose else ())]))
            writer = csv.DictWriter(target, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            frames = iter(itertools.groupby(reader, lambda row: int(row['frame'])))
            current = next(frames, None)
            count = 0
            identity_fields = {}
            for index, frame in enumerate(self.frames):
                rows = {}
                if current is not None and current[0] == frame:
                    rows = {int(row['point_id']): row for row in current[1]}
                    current = next(frames, None)
                for point, identity in enumerate(self.point_ids):
                    end = storage_end_frames(self.track_policy)[str(identity)]
                    if identity in self.deleted_ids or end is None or frame > end or frame < self.query_frames[point]:
                        continue
                    row = dict(rows.get(identity, {}))
                    if identity in rows:
                        identity_fields[identity] = {key: row[key] for key in ('category', 'backend') if row.get(key)}
                    else:
                        # A manually extended/new row belongs to the same track,
                        # even though its coordinates came from an annotation.
                        row.update(identity_fields.get(identity, {}))
                    valid = bool(visible[index, point])
                    unchanged = (identity in rows and valid == self.original_visible[index, point] and
                                 np.array_equal(xy[index, point], self.original_xy[index, point]))
                    if not unchanged:
                        corrected_pose = poses.correct(identity, int(frame), row, xy[index, point]) if valid and has_pose else None
                        row.update({key: '' for key in cleared if key in fields})
                        row.update({key: 0 for key in flags if key in fields})
                        if 'pose_reason' in fields:
                            row['pose_reason'] = 'manual_center_or_visibility_changed'
                        if corrected_pose is not None:
                            row.update(corrected_pose)
                    elif has_pose and valid and labels[index, point] != 'original' and not row.get('warp_h00'):
                        corrected_pose = poses.correct(identity, int(frame), row, xy[index, point])
                        if corrected_pose is not None:
                            row.update(corrected_pose)
                    score = row.get('quality_score') if unchanged else None
                    row.update(frame=int(frame), point_id=identity, x=xy[index, point, 0], y=xy[index, point, 1],
                               visible=int(valid), quality_score=score if score not in (None, '') else (1 if valid else -1),
                               qa_unsmoothed_x=float(xy[index, point, 0]), qa_unsmoothed_y=float(xy[index, point, 1]),
                               manual_origin=labels[index, point])
                    if row.get('mask'):
                        mask = json.loads(row['mask']) if isinstance(row['mask'], str) else dict(row['mask'])
                        if isinstance(mask, dict) and mask.get('path'):
                            asset = contained_path(mask_source/mask['path'], 'data')
                            mask['path'] = os.path.relpath(asset, mask_target)
                        row['mask'] = json.dumps(mask, separators=(',', ':'))
                    writer.writerow(row)
                    count += 1
            self.pose_correction_summary = poses.counts
            return count

    def save(self, output=None, *, tail="keep", join_frame=None, pose_gap_frames=None, interpolation_gap_frames=None):
        """Keep JSON as the user-facing format when reviewing a JSON collection."""
        if interpolation_gap_frames is not None:
            if (isinstance(interpolation_gap_frames, bool) or not isinstance(interpolation_gap_frames, int)
                    or not 1 <= interpolation_gap_frames <= 16):
                raise ValueError('Center interpolation gap must be an integer in [1,16] source frames')
            self.interpolation_gap_frames = interpolation_gap_frames
        if pose_gap_frames is not None:
            if isinstance(pose_gap_frames, bool) or not isinstance(pose_gap_frames, int) or not 0 <= pose_gap_frames <= 16:
                raise ValueError('Pose interpolation gap must be an integer in [0,16] source frames')
            self.pose_gap_frames = pose_gap_frames
        json_output = output is not None and Path(output).suffix.lower() == '.json'
        json_default = (self.public_input.suffix.lower() == '.json' or
                        self.output is not None and Path(self.output).suffix.lower() == '.json')
        if not json_output and not (output is None and json_default):
            return self._save_csv(output, tail=tail, join_frame=join_frame)
        from .track_json import export_tracks_json, is_track_json
        output = contained_path(output or self.output or self.public_tracks.parent/'corrected/tracks.json', 'data')
        protected = {self.public_tracks, self.video}
        if self.public_tracks.suffix.lower() == '.csv':
            protected.add(self.public_tracks.with_suffix('.json'))
        if output in protected:
            raise ValueError('Manual corrections need a separate JSON; original tracks/video are immutable')
        origin = self.metadata.get('json_source')
        if origin and file_digest(self.public_tracks) != origin['sha256']:
            raise ValueError('Original JSON tracks changed while editing; reload before saving')
        if output.exists():
            if not is_track_json(output):
                raise ValueError('Output is not a track collection; choose a fresh JSON filename')
            previous = TrackEdits(output)
            if previous.public_tracks != self.public_tracks:
                raise ValueError('Output belongs to another track; choose a fresh JSON filename')
        output.parent.mkdir(parents=True, exist_ok=True)
        state = {key: deepcopy(getattr(self, key)) for key in
                 ('output', 'tail', 'join_frame', '_saved_anchors', '_saved_deleted_ids',
                  '_saved_reacquire_seconds', '_saved_interpolation_gap_frames',
                  'interpolation_gap_frames', 'opened_metadata', 'has_saved_policy')}
        try:
            with tempfile.TemporaryDirectory(prefix='.review-json-', dir=output.parent) as folder:
                csv_path = self._save_csv(Path(folder)/'points.csv', tail=tail, join_frame=join_frame)
                archive_files([output], sequence_id(self.video))
                export_tracks_json(csv_path, output)
            self.output = output
            return output
        except BaseException:
            for key, value in state.items():
                setattr(self, key, value)
            raise

    def _save_csv(self, output=None, *, tail="keep", join_frame=None):
        xy, visible, labels = self.preview(tail, join_frame)
        output = contained_path(output or self.output or self.tracks.parent/"manual/points.csv", "data")
        sidecar = output.with_suffix(".json")
        protected = {self.tracks, self.tracks.with_suffix(".json"), self.video}
        if output.suffix.lower() != ".csv" or output in protected or sidecar in protected:
            raise ValueError("manual edits need a separate CSV; original tracks/video are immutable")
        if file_digest(self.tracks) != self._base_digest or file_digest(self.tracks.with_suffix(".json")) != self._metadata_digest:
            raise ValueError("original tracks changed while editing; reload before saving")
        if [self.video.stat().st_size, self.video.stat().st_mtime_ns] != self._source_stat:
            raise ValueError("source video changed while editing; restore the tracked original")
        if output.exists() or sidecar.exists():
            existing = self._metadata(output)
            base = existing.get("manual_edits", {}).get("base_tracks")
            if base is None or (output.parent/base).resolve() != self.tracks:
                raise ValueError("output belongs to another track; choose a fresh manual CSV")
        output.parent.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        pending = output.with_name(f".{output.name}.{token}.partial")
        pending_json = pending.with_name(pending.name+".json")
        backups = {}
        try:
            row_count = self._write_rows(pending, xy, visible, labels)
            ids = self.active_point_ids
            columns = [self._point_index[identity] for identity in ids]
            policy = deepcopy(self.track_policy)
            for key in ('point_start_frames', 'point_end_frames', 'point_storage_end_frames', 'point_modes'):
                if key in policy:
                    policy[key] = {str(identity): policy[key][str(identity)] for identity in ids}
            metadata = {"schema_version": 1, "kind": "rgb_point_tracks", "tracker": "manual",
                "tracks": output.name, "tracks_bytes": pending.stat().st_size, "tracks_sha256": file_digest(pending),
                "source_video": os.path.relpath(self.video, output.parent), "source_size_px": [self.width, self.height],
                "source_file_stat": self._source_stat, "source_metadata_fps": self.metadata.get("source_metadata_fps"),
                "coordinate_space": DISPLAY_COORDINATE_SPACE, "video_geometry_version": VIDEO_GEOMETRY_VERSION,
                "display_rotation_degrees": display_rotation(self.metadata), "point_ids": ids,
                "query_frame": int(self.frames[0]), "frames": len(self.frames),
                "query_frames": [self.query_frames[point] for point in columns],
                "query_points_xy": [xy[int(self.query_frames[point]-self.frames[0]),point].tolist() for point in columns],
                "track_policy": policy, "point_rows": row_count,
                "score_column": "quality_score", "score_kind": "original score for unchanged rows; signed visibility flag for corrected rows",
                "visibility": "manual/interpolated validity or unchanged original validity; not measured physical visibility",
                "timing": "original zero-based source frame IDs; linear positions use source frame numbers",
                "manual_edits": {"schema_version": 1, "base_tracks": os.path.relpath(self.tracks, output.parent),
                    "base_tracks_sha256": self._base_digest, "base_metadata_sha256": self._metadata_digest,
                    "tail": tail, "join_frame": int(join_frame) if join_frame is not None else None,
                    "pose_gap_frames": self.pose_gap_frames,
                    "interpolation_gap_frames": self.interpolation_gap_frames,
                    "pose_corrections": self.pose_correction_summary,
                    "deleted_point_ids": sorted(self.deleted_ids),
                    "anchors": {str(identity): [{"frame": frame, "x": value[0], "y": value[1], "visible": value[2]}
                                for frame, value in sorted(anchors.items())] for identity, anchors in self.anchors.items()}}}
            for key in ('warp_geometry', 'pose_method', 'pose_semantics', 'patch_support', 'track_pose_columns'):
                if key in self.metadata:
                    metadata[key] = deepcopy(self.metadata[key])
            if 'point_labels' in self.metadata:
                metadata['point_labels'] = [deepcopy(self.metadata['point_labels'][point]) for point in columns]
            if 'pose_references' in self.metadata:
                metadata['pose_references'] = {str(identity): deepcopy(self.metadata['pose_references'][str(identity)])
                    for identity in ids if str(identity) in self.metadata['pose_references']}
            if 'query_patches' in self.metadata:
                metadata['query_patches'] = [deepcopy(self.metadata['query_patches'][point]) for point in columns]
                for patch in metadata['query_patches']:
                    if patch.get('mask'):
                        patch['mask'] = os.path.relpath(self.tracks.parent/patch['mask'], output.parent)
            require_no_output_references(metadata)
            write_json(pending_json, metadata)
            archive_files([output, sidecar], sequence_id(self.video))
            for path in (output, sidecar):
                if path.is_file():
                    backup = path.with_name(f".{path.name}.{token}.previous")
                    os.link(path, backup)
                    backups[path] = backup
            try:
                pending.replace(output)
                pending_json.replace(sidecar)
            except BaseException:
                for path in (output, sidecar):
                    if path in backups:
                        backups[path].replace(path)
                    else:
                        path.unlink(missing_ok=True)
                raise
        finally:
            pending.unlink(missing_ok=True)
            pending_json.unlink(missing_ok=True)
            for backup in backups.values():
                backup.unlink(missing_ok=True)
        self.output, self.tail, self.join_frame = output, tail, join_frame
        self._saved_anchors = deepcopy(self.anchors)
        self._saved_deleted_ids = self.deleted_ids.copy()
        self._saved_reacquire_seconds = self.reacquire_seconds
        self._saved_interpolation_gap_frames = self.interpolation_gap_frames
        self.opened_metadata, self.has_saved_policy = deepcopy(metadata), True
        return output

    def save_versions(self, folder=None, *, step=32, tail='keep', join_frame=None, review=None):
        """Save immutable-input QA derivatives; no model or video rendering is run."""
        if step not in (8, 16, 32) or isinstance(step, bool):
            raise ValueError('QA review step must be 32, 16 or 8 source frames')
        from .smoothing import smooth_tracks
        folder = contained_path(folder or self.public_input.parent/'qa', 'data')
        smoothed = folder/'smoothed/tracks.json'
        if smoothed.exists():
            raise ValueError('Choose a new QA folder; a smoothed version already exists')
        interpolated = self.save(folder/'interpolated/tracks.json', tail=tail,
                                 join_frame=join_frame, pose_gap_frames=step//2,
                                 interpolation_gap_frames=step//2)
        result = smooth_tracks(interpolated, smoothed, window_frames=7 if step >= 16 else 5,
                               max_shift_px=2.)
        record = dict(protocol='source-track-qa-v3', source_video=os.path.relpath(self.video, folder),
                      original_tracks=os.path.relpath(self.public_tracks, folder),
                      original_tracks_sha256=file_digest(self.public_tracks), step=step, backtrack_step=step//2,
                      edits={key: deepcopy(value) for key, value in self.opened_metadata['manual_edits'].items()
                             if key in ('anchors', 'deleted_point_ids', 'tail', 'join_frame',
                                        'pose_gap_frames', 'interpolation_gap_frames')},
                      review=review or {})
        require_no_output_references(record)
        write_json(folder/'edits.json', record)
        return dict(interpolated=str(interpolated), smoothed=result['output'], edits=str(folder/'edits.json'))
