"""Small source references and a GUI-independent point-labeling controller."""
from copy import deepcopy
from dataclasses import dataclass
import csv
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from video_annotation.common.annotations import EXTENSIONS
from video_annotation.common.source_paths import video_key
from video_annotation.common.video import probe_video
from .tapnextpp import ROOT, contained_path, query_tensor_array, video_frames
from .video_geometry import DISPLAY_COORDINATE_SPACE, display_rotation, rotate_points_xy
from .reference_store import (collection_root, ensure_reference_owner, reference_location,
                              existing_references, select_reference)
from .point_categories import normalize_point_labels


REFERENCE_COLUMNS = ['frame', 'point_id', 'x', 'y', 'radius', 'mask']
BBOX_COLUMNS = ['bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']


class AmbiguousReferenceOrientation(ValueError):
    """Legacy dimensions cannot distinguish encoded and displayed point space."""


def discover_videos(folder, recursive=True, skipped=None):
    folder = contained_path(folder, "data")
    if not folder.is_dir():
        raise ValueError(f"source folder does not exist: {folder}")
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    videos = sorted({p.resolve() for p in candidates if p.is_file() and
                   p.suffix.lower() in EXTENSIONS and
                   not any(part.startswith('.') for part in p.relative_to(folder).parts)}, key=str)
    seen, valid = {}, []
    for video in videos:
        try:
            contained_path(video, "data")
            if len(list(video_frames(video, limit=2))) < 2:
                raise ValueError("need at least two decodable video frames")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            if skipped is not None:
                skipped.append((video, str(exc)))
            continue
        identity = sequence_id(video)
        if identity in seen and seen[identity] != video:
            raise ValueError(f"source naming collision: {seen[identity]} and {video}; rename one source")
        seen[identity] = video
        valid.append(video)
    return valid


def sequence_id(video):
    """An exact, unambiguous source key, also usable as a nested history path."""
    return video_key(video).as_posix()


def source_key(video):
    """Preserve the full source hierarchy and filename extension."""
    return video_key(video)


def reference_path(video, source_root=None):
    """Prefer source-owned canonical files, reading unambiguous legacy labels."""
    video = contained_path(video, 'data')
    canonical = reference_location(video, 'points', source_root=source_root)
    if canonical.is_file() or canonical.with_suffix('.json').is_file():
        return canonical
    candidates = existing_references(video, 'points')
    legacy = video.with_name(video.name + '.points.json')
    if legacy.is_file():
        candidates.append(legacy)
    selected = select_reference(candidates, 'points')
    return selected or canonical


def read_reference_file(path):
    """Read a canonical point CSV/sidecar pair or an older point JSON."""
    path = contained_path(path, 'data')
    metadata = path.with_suffix('.json') if path.suffix.lower() == '.csv' else path
    value = json.loads(metadata.read_text())
    if not isinstance(value, dict):
        raise ValueError('Point reference must be a JSON object')
    if path.suffix.lower() == '.json' and value.get('kind') == 'rgb_point_reference':
        path = path.with_suffix('.csv')
    if path.suffix.lower() == '.csv':
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames not in (REFERENCE_COLUMNS, REFERENCE_COLUMNS + BBOX_COLUMNS):
                raise ValueError('Point reference CSV needs frame,point_id,x,y,radius,mask '
                                 'and optional bbox_x,bbox_y,bbox_w,bbox_h')
            rows = list(reader)
        if not rows:
            raise ValueError('Point reference CSV must contain at least one point')
        frames = [int(row['frame']) for row in rows]
        value.update(frame=min(frames), point_frames=frames, point_ids=[int(row['point_id']) for row in rows],
                     points_xy=[[float(row['x']), float(row['y'])] for row in rows],
                     patches=[{'radius': int(row['radius']), **({'mask': row['mask']} if row['mask'] else {})}
                              for row in rows])
        for row, patch in zip(rows, value['patches']):
            box = [row.get(key, '') for key in BBOX_COLUMNS]
            if any(box):
                if not all(box):
                    raise ValueError('A reference box needs all four bbox values')
                box = np.asarray(box, float)
                if not np.isfinite(box).all() or (box[:2] < 0).any() or (box[2:] <= 0).any():
                    raise ValueError('Reference boxes must be finite positive in-frame XYWH')
                patch['bbox_xywh'] = box.tolist()
    value['point_labels'] = normalize_point_labels(value.get('point_labels'), len(value.get('points_xy', [])))
    value['_reference_path'] = str(path)
    return value


def validate_reference(value, video, width, height, *, source=None, path=None, source_root=None):
    if not isinstance(value, dict):
        raise ValueError("point reference must be a JSON object")
    frame = value.get("frame")
    if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
        raise ValueError("reference frame must be a nonnegative integer")
    source = source or probe_video(video)[0]
    if (width, height) != (source["width"], source["height"]):
        raise ValueError("reference image dimensions differ from the displayed video raster")
    path = contained_path(path or value.get('_reference_path') or reference_path(video, source_root), 'data')
    if "source" in value and (path.parent / value["source"]).resolve() != Path(video).resolve():
        raise ValueError("point reference belongs to a different source video")
    dimensions = (value.get("width"), value.get("height"))
    rotation = display_rotation(source)
    space = value.get("coordinate_space")
    points = value.get("points_xy")
    if space is not None and space != DISPLAY_COORDINATE_SPACE:
        raise ValueError("unknown point reference coordinate space")
    if space == DISPLAY_COORDINATE_SPACE:
        if display_rotation(value) != rotation:
            raise ValueError("video display rotation changed since the point reference was saved")
    elif rotation:
        encoded = tuple(source["encoded_size_px"])
        if encoded == (width, height) or None in dimensions:
            raise AmbiguousReferenceOrientation(
                "Legacy saved points have an ambiguous display orientation. Open annotate, "
                "reselect points on the displayed frame and Save; the previous reference stays unchanged until Save.")
        if dimensions == encoded:
            query_tensor_array(points, *encoded, space_name="encoded reference raster")
            points = rotate_points_xy(points, encoded, rotation)
            dimensions = (width, height)
    if dimensions != (None, None) and dimensions != (width, height):
        raise ValueError("video dimensions changed since the point reference was saved")
    query_tensor_array(points, width, height)
    frames = value.get('point_frames', [frame] * len(points))
    if (not isinstance(frames, list) or len(frames) != len(points) or
            any(isinstance(f, bool) or not isinstance(f, (int, np.integer)) or f < 0 or
                f >= source.get('number_of_frames', float('inf')) for f in frames)):
        raise ValueError('Reference point frames must be source frame indices, one per point')
    frame = min(frames)
    identities = value.get('point_ids', list(range(len(points))))
    if (not isinstance(identities, list) or len(identities) != len(points) or
            any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in identities) or
            len(set(identities)) != len(identities)):
        raise ValueError('Reference point IDs must be unique nonnegative integers, one per point')
    result = {"source": os.path.relpath(video, path.parent),
            "frame": frame, "point_frames": [int(f) for f in frames], "points_xy": np.asarray(points, dtype=float).tolist(),
            "point_ids": [int(i) for i in identities],
            "width": width, "height": height, "coordinate_space": DISPLAY_COORDINATE_SPACE,
            "display_rotation_degrees": rotation, '_reference_path': str(path)}
    result['point_labels'] = normalize_point_labels(value.get('point_labels'), len(points))
    if value.get('source_root'):
        result['source_root'] = value['source_root']
    if "patches" in value:
        from .regions import normalize_patches
        if rotation and space is None and dimensions != (value.get("width"), value.get("height")):
            raise AmbiguousReferenceOrientation("Legacy point masks need review in displayed coordinates before reuse")
        result["patches"] = normalize_patches(value["patches"], result["points_xy"], (width, height), path.parent)
    return result


def read_reference(video, width, height, *, source=None, source_root=None):
    return validate_reference(read_reference_file(reference_path(video, source_root)), video, width, height,
                              source=source, source_root=source_root)


def save_reference(video, frame, points, width, height, patches=None, *, source_root=None, point_ids=None,
                   mask_base=None, point_frames=None, point_labels=None):
    path = reference_location(video, 'points', source_root=source_root)
    reference_path(video, source_root)  # Reject unresolved conflicting legacy histories before writing.
    ensure_reference_owner(path, video)
    source = probe_video(video)[0]
    value = validate_reference({"frame": frame, "points_xy": points,
                               **({"point_frames": point_frames} if point_frames is not None else {}),
                               'point_labels': point_labels,
                               "coordinate_space": DISPLAY_COORDINATE_SPACE,
                               "display_rotation_degrees": display_rotation(source),
                               **({'point_ids': point_ids} if point_ids is not None else {})},
                              video, width, height, source=source, path=path)
    from .regions import persist_patch_masks
    value['patches'] = persist_patch_masks(patches, points, (width, height), video,
                                            base=mask_base, reference_file=path)
    value['source_root'] = os.path.relpath(collection_root(video, source_root), path.parent)
    from video_annotation.common.validation import require_no_output_references
    # Only serialized dependencies matter, even when the workspace itself is under outputs/.
    require_no_output_references({k: v for k, v in value.items() if k != "_reference_path"})
    metadata = path.with_suffix('.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary_json = metadata.with_name(metadata.name + '.partial')
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    with_boxes = any('bbox_xywh' in patch for patch in value['patches'])
    writer.writerow(REFERENCE_COLUMNS + (BBOX_COLUMNS if with_boxes else []))
    for start, identity, point, patch in zip(value['point_frames'], value['point_ids'], value['points_xy'], value['patches']):
        writer.writerow([start, identity, *point, patch['radius'], patch.get('mask', ''),
                         *(patch.get('bbox_xywh', ['', '', '', '']) if with_boxes else [])])
    stored = {key: val for key, val in value.items() if not key.startswith('_') and
              key not in ('frame', 'point_frames', 'point_ids', 'points_xy', 'patches')}
    stored.update(schema_version=1, kind='rgb_point_reference')
    previous_metadata = metadata.read_bytes() if metadata.is_file() else None
    replaced_metadata = False
    try:
        temporary.write_text(buffer.getvalue())
        temporary_json.write_text(json.dumps(stored, indent=2, allow_nan=False) + '\n')
        temporary_json.replace(metadata)
        replaced_metadata = True
        temporary.replace(path)
    except BaseException:
        if replaced_metadata:
            if previous_metadata is None:
                metadata.unlink(missing_ok=True)
            else:
                temporary_json.write_bytes(previous_metadata)
                temporary_json.replace(metadata)
        raise
    finally:
        temporary.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)
    return value


@dataclass(frozen=True)
class DisplayTransform:
    """Pixel-center mapping through the actual rounded, letterboxed image size."""
    width: int
    height: int
    canvas_width: int
    canvas_height: int

    @property
    def geometry(self):
        scale = min(self.canvas_width / self.width, self.canvas_height / self.height)
        dw, dh = max(1, round(self.width * scale)), max(1, round(self.height * scale))
        return (self.canvas_width - dw) // 2, (self.canvas_height - dh) // 2, dw, dh

    def to_source(self, x, y):
        left, top, dw, dh = self.geometry
        if not (left <= x < left + dw and top <= y < top + dh):
            return None
        return [float(np.clip((x - left + .5) * self.width / dw - .5, 0, self.width - 1)),
                float(np.clip((y - top + .5) * self.height / dh - .5, 0, self.height - 1))]

    def to_canvas(self, x, y):
        left, top, dw, dh = self.geometry
        return (left + (x + .5) * dw / self.width - .5,
                top + (y + .5) * dh / self.height - .5)


class PointController:
    """All editing/navigation is testable without Tk, Pillow, Torch or a display."""

    def __init__(self, videos, frame=0, reader=None, default_radius=32,
                 source_dir=None, recursive=True, source_root=None):
        if not videos:
            raise ValueError("no source videos found")
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise ValueError("default reference frame must be a nonnegative integer")
        self.videos = [contained_path(p, "data") for p in videos]
        self.source_dir = (contained_path(source_dir, "data") if source_dir is not None
                           else Path(os.path.commonpath([str(p.parent) for p in self.videos])))
        self.source_root = contained_path(source_root or source_dir, 'data') if source_root or source_dir else None
        self.recursive = bool(recursive)
        self.default_frame, self.reader = frame, reader or self._read_frame
        self.index = 0
        self.busy = self.dirty = self.finished = False
        self.default_radius = default_radius
        self.points, self.patches, self.point_ids, self.point_labels, self.undo_stack = [], [], [], [], []
        self._frame_points = {}
        self.load(0)

    @staticmethod
    def _read_frame(video, frame):
        from video_annotation.common.frame_reader import read_video_frame
        return read_video_frame(video, frame)

    @property
    def video(self):
        return self.videos[self.index]

    @property
    def reference_file(self):
        return reference_path(self.video, self.source_root)

    def _idle(self):
        if self.busy:
            raise ValueError("wait for processing or cancel it first")

    def load(self, index):
        self._idle()
        video = self.videos[index]
        path = reference_path(video, self.source_root)
        value = read_reference_file(path) if path.is_file() else None
        if value is not None and (not isinstance(value, dict) or
                not isinstance(value.get("frame"), int) or isinstance(value.get("frame"), bool) or value["frame"] < 0):
            raise ValueError(f"point reference must be an object with a nonnegative integer frame: {path}")
        frame = value["frame"] if value is not None else self.default_frame
        image = self.reader(video, frame)
        if image is None:
            raise ValueError(f"cannot decode frame {frame}: {video}")
        h, w = image.shape[:2]
        notice = ""
        try:
            reference = validate_reference(value, video, w, h, path=path) if value is not None else None
            if reference and display_rotation(reference) and (value.get("width"), value.get("height")) != (w, h):
                notice = "Legacy points rotated into displayed coordinates in memory. Review their positions, then Save to confirm."
        except AmbiguousReferenceOrientation as exc:
            reference, notice = None, str(exc)
        self.index, self.frame, self.image = index, frame, image
        self._frame_points = {}
        self._preserve_point_ids = False
        if reference:
            from .regions import load_patch_regions
            radii, masks = load_patch_regions(reference, video, self.default_radius)
            identities = reference['point_ids']
            # Even consecutive IDs can identify linked tracks in a hidden view.
            self._preserve_point_ids = True
            for start, identity, point, radius, mask, label, patch in zip(reference['point_frames'], identities,
                    reference['points_xy'], radii, masks, reference['point_labels'],
                    reference.get('patches',[{} for _ in reference['points_xy']])):
                group = self._frame_points.setdefault(start, [[], [], [], []])
                group[0].append(point)
                group[1].append({'radius': radius, 'mask': mask,
                    **({'bbox_xywh':patch['bbox_xywh']} if patch.get('bbox_xywh') is not None else {})})
                group[2].append(identity)
                group[3].append(label)
        self.points, self.patches, self.point_ids, self.point_labels = self._frame_points.setdefault(frame, [[], [], [], []])
        self._next_point_id = max((identity for group in self._frame_points.values()
                                   for identity in group[2]), default=-1) + 1
        self.undo_stack, self.dirty, self.finished = [], False, False
        self.reference_notice = notice
        self.dirty = bool(reference and notice)

    def _store_frame(self):
        self._frame_points[self.frame] = [self.points, self.patches, self.point_ids, self.point_labels]

    @property
    def reference_frames(self):
        self._store_frame()
        return sorted(frame for frame, group in self._frame_points.items() if group[0])

    def starts_by_type(self):
        """List the start frame of each draft reference, grouped by feature."""
        self._store_frame()
        starts = {}
        for frame, group in self._frame_points.items():
            for label in group[3]:
                starts.setdefault(label['category'], []).append(frame)
        return starts

    def all_reference(self):
        """Return all per-point queries; changing the displayed frame never discards them."""
        self._store_frame()
        rows = sorted((identity, start, point, patch, label)
                      for start, group in self._frame_points.items()
                      for identity, point, patch, label in zip(group[2], group[0], group[1], group[3]))
        if not rows:
            raise ValueError('Annotate at least one point before saving or tracking')
        h, w = self.image.shape[:2]
        return {'frame': min(row[1] for row in rows), 'point_frames': [row[1] for row in rows],
                'point_ids': [row[0] for row in rows], 'points_xy': [row[2] for row in rows],
                'patches': [row[3] for row in rows], 'width': w, 'height': h,
                'point_labels': [deepcopy(row[4]) for row in rows],
                'coordinate_space': DISPLAY_COORDINATE_SPACE,
                'display_rotation_degrees': display_rotation(probe_video(self.video)[0]),
                '_reference_path': str(self.reference_file)}

    def load_frame(self, frame):
        self._idle()
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise ValueError("frame must be a nonnegative integer")
        image = self.reader(self.video, frame)
        if image is None:
            raise ValueError(f"cannot decode frame {frame}")
        self._store_frame()
        self.frame, self.image = frame, image
        self.points, self.patches, self.point_ids, self.point_labels = self._frame_points.setdefault(frame, [[], [], [], []])
        self.reference_notice = ""

    def _remember(self):
        self._store_frame()
        self.undo_stack.append((self.frame, deepcopy(self._frame_points)))

    def edit(self, points):
        self._idle()
        previous = self.patches
        previous_ids = self.point_ids
        previous_labels = self.point_labels
        self._remember()
        self.patches = [deepcopy(previous[index]) if index < len(self.points) and list(point) == self.points[index]
                        else {"radius": self.default_radius, "mask": None} for index, point in enumerate(points)]
        self.point_ids = previous_ids[:len(points)]
        self.point_ids += list(range(self._next_point_id, self._next_point_id + len(points) - len(self.point_ids)))
        self.point_labels = deepcopy(previous_labels[:len(points)])
        self.point_labels += normalize_point_labels(None, len(points) - len(self.point_labels))
        self.points = [list(p) for p in points]
        self._compact_ids()
        self.dirty = True

    def _compact_ids(self):
        self._store_frame()
        identities = sorted(identity for group in self._frame_points.values() for identity in group[2])
        if self._preserve_point_ids:
            self._next_point_id = max(identities, default=-1) + 1
            return
        compact = {identity: index for index, identity in enumerate(identities)}
        for group in self._frame_points.values():
            group[2][:] = [compact[identity] for identity in group[2]]
        self._next_point_id = len(identities)

    def add(self, point, *, label=None):
        h, w = self.image.shape[:2]
        query_tensor_array([point], w, h)
        checked = normalize_point_labels([label] if label is not None else None, 1)[0]
        self.edit([*self.points, point])
        self.point_labels[-1] = checked

    def add_box(self, start, end):
        """Store one undoable, source-pixel object reference without a mask."""
        from video_annotation.common.geometry import box_geometry
        h, w = self.image.shape[:2]
        corners = np.clip([start, end], [0, 0], [w, h])
        x, y = corners.min(axis=0)
        width, height = np.ptp(corners, axis=0)
        if min(width, height) < 1:
            return False
        box = list(map(float, (x, y, width, height)))
        geometry = box_geometry(box)
        self.add([geometry['center_x'], geometry['center_y']], label={'category': 'object_center'})
        self.patches[-1].update(bbox_xywh=box, radius=max(4, int(np.ceil(geometry['circle_radius']))))
        return True

    def remove(self, index):
        self.remove_many([index])

    def _indices(self, indices):
        indices = sorted(set(indices))
        if not indices or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                              or not 0 <= i < len(self.points) for i in indices):
            raise ValueError("Select existing points first")
        return indices

    def remove_many(self, indices):
        self._idle()
        indices = self._indices(indices)
        self._remember()
        for index in reversed(indices):
            self.points.pop(index)
            self.patches.pop(index)
            self.point_ids.pop(index)
            self.point_labels.pop(index)
        self._compact_ids()
        self.dirty = True

    def undo(self):
        self._idle()
        if self.undo_stack:
            frame, groups = self.undo_stack.pop()
            if frame != self.frame:
                image = self.reader(self.video, frame)
                if image is None:
                    raise ValueError(f'cannot decode frame {frame}')
                self.frame, self.image = frame, image
            self._frame_points = groups
            self.points, self.patches, self.point_ids, self.point_labels = groups.setdefault(frame, [[], [], [], []])
            self._compact_ids()
            self.dirty = True

    def set_patch(self, index, radius=None, mask=..., point_xy=None):
        if point_xy is None:
            self.set_patches([index], radius=... if radius is None else radius, mask=mask)
            return
        self._idle()
        self._indices([index])
        from .regions import normalize_patches, load_patch_regions
        h, w = self.image.shape[:2]
        query_tensor_array([point_xy], w, h)
        patch = deepcopy(self.patches[index])
        if radius is not None:
            patch['radius'] = radius
        if mask is not ...:
            patch['mask'] = mask
        checked = normalize_patches([patch], [point_xy], (w, h), self.video.parent)[0]
        _, masks = load_patch_regions({'points_xy': [point_xy], 'patches': [checked],
                                       'width': w, 'height': h,
                                       '_reference_path': str(self.video.parent / '_draft.json')}, self.video)
        checked['mask'] = masks[0]
        self._remember()
        self.points[index], self.patches[index] = list(map(float, point_xy)), checked
        self.dirty = True

    def set_labels(self, indices, label):
        """Assign a category/properties label to selected points as one undoable edit."""
        self._idle()
        indices = self._indices(indices)
        checked = normalize_point_labels([label], 1)[0]
        self._remember()
        for index in indices:
            self.point_labels[index] = deepcopy(checked)
        self.dirty = True

    def set_patches(self, indices, *, radius=..., mask=...):
        """Validate the whole batch before making one undoable edit."""
        self._idle()
        indices = self._indices(indices)
        from .regions import normalize_patches, load_patch_regions
        h, w = self.image.shape[:2]
        updates = []
        for index in indices:
            value = deepcopy(self.patches[index])
            if radius is not ...:
                value['radius'] = radius
            if mask is not ...:
                value['mask'] = mask
            checked = normalize_patches([value], [self.points[index]], (w, h), self.video.parent)[0]
            checked.setdefault('mask', None)
            if checked['mask'] is not None:
                _, masks = load_patch_regions({'points_xy': [self.points[index]], 'patches': [checked],
                                               'width': w, 'height': h,
                                               '_reference_path': str(self.video.parent / '_draft.json')}, self.video)
                checked['mask'] = masks[0]
            updates.append((index, checked))
        self._remember()
        for index, checked in updates:
            self.patches[index] = checked
        self.dirty = True

    def save(self):
        self._idle()
        draft = self.all_reference()
        value = save_reference(self.video, draft['frame'], draft['points_xy'], draft['width'], draft['height'],
                               patches=draft['patches'], source_root=self.source_root,
                               point_ids=draft['point_ids'], point_frames=draft['point_frames'],
                               point_labels=draft['point_labels'])
        self.dirty = False
        self.reference_notice = ""
        return value

    def next(self):
        self._idle()
        if self.index + 1 == len(self.videos):
            self.finished = True
        else:
            self.load(self.index + 1)

    def save_and_next(self, process=None):
        value = self.save()
        if process:
            process(self.video, value)  # A failure must leave this video selected.
        self.next()
