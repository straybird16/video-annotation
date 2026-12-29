"""Small shared visibility gate for bounded point reacquisition in source time."""
import math
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .backends import NEURAL_POINTS

DEFAULT_REACQUIRE_SECONDS = 0.5
POINT_MODES = ('bounded', 'retain_native')


def resolve_point_modes(metadata, point_ids=None, *, backend=None):
    """Resolve persistent per-ID lifetime behavior, independently of task labels.

    Native TAP predictions retain later reappearances. Unknown legacy/manual
    exports stay bounded unless their original resolved modes were preserved.
    """
    ids = list(metadata.get('point_ids', ()) if point_ids is None else point_ids)
    stored = metadata.get('track_policy', {}).get('point_modes', {})
    if not isinstance(stored, dict) or any(mode not in POINT_MODES for mode in stored.values()):
        raise ValueError('Point lifetime modes must be bounded or retain_native')
    default = 'retain_native' if (backend or metadata.get('tracker')) in NEURAL_POINTS else 'bounded'
    return {str(identity): stored.get(str(identity), stored.get(identity, default)) for identity in ids}


def storage_end_frames(policy):
    """Stored-row bounds; legacy exports use their last-visible endpoints."""
    return policy.get('point_storage_end_frames', policy.get('point_end_frames', {}))


def validate_reacquire_seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('Reacquisition seconds must be a finite nonnegative number')
    return float(value)


class TrackLifecycle:
    """Accept native recovery only within the window since the first missing frame."""

    def __init__(self, point_ids, fps, reacquire_seconds=DEFAULT_REACQUIRE_SECONDS, *, start_frames=None,
                 point_modes=None):
        if isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Source FPS must be positive for track loss timing')
        self.ids = list(point_ids)
        self.start_frames = [None] * len(self.ids) if start_frames is None else list(start_frames)
        if len(self.start_frames) != len(self.ids) or any(start is not None and
                (isinstance(start, bool) or not isinstance(start, (int, np.integer)) or start < 0)
                for start in self.start_frames):
            raise ValueError('Track starts must be nonnegative source frames, one per point')
        self.start_frames = [None if value is None else int(value) for value in self.start_frames]
        self.seconds = validate_reacquire_seconds(reacquire_seconds)
        self.fps = float(fps)
        self.missing_since = [None] * len(self.ids)
        self.last_valid = [None] * len(self.ids)
        self.last_stored = [None] * len(self.ids)
        self.point_modes = resolve_point_modes({'point_ids': self.ids,
            'track_policy': {'point_modes': {} if point_modes is None else point_modes}})
        self.terminated = np.zeros(len(self.ids), bool)
        self.previous_frame = None

    def step(self, frame, visible, reset_ids=()):
        if self.previous_frame is not None and frame != self.previous_frame + 1:
            raise ValueError('Track loss policy requires consecutive source frames')
        native = np.asarray(visible, bool)
        if native.shape != (len(self.ids),):
            raise ValueError('Track loss policy needs one visibility value per point')
        accepted = native.copy()
        reset_ids = set(reset_ids)
        for index, good in enumerate(native):
            if self.start_frames[index] is not None and frame < self.start_frames[index]:
                accepted[index] = False
                continue
            self.last_stored[index] = int(frame)
            if self.point_modes[str(self.ids[index])] == 'retain_native':
                if good:
                    self.last_valid[index] = int(frame)
                continue
            if self.ids[index] in reset_ids and good:
                self.terminated[index] = False
                self.missing_since[index] = None
            missing = self.missing_since[index]
            if missing is not None and (frame - missing) / self.fps > self.seconds + 1e-12:
                self.terminated[index] = True
            if self.terminated[index]:
                accepted[index] = False
            elif good:
                self.last_valid[index] = int(frame)
                self.missing_since[index] = None
            else:
                if missing is None:
                    self.missing_since[index] = int(frame)
                if self.seconds == 0:
                    self.terminated[index] = True
        self.previous_frame = int(frame)
        return accepted

    def metadata(self):
        value = {'version': 1, 'reacquire_seconds': self.seconds, 'source_fps': self.fps,
                 'trimmed_terminal_rows': True,
                 'point_modes': dict(self.point_modes),
                 'point_end_frames': {str(identity): frame for identity, frame in zip(self.ids, self.last_valid)}}
        if 'retain_native' in self.point_modes.values():
            value['version'] = 2
            value['point_storage_end_frames'] = {
                str(identity): (stored if self.point_modes[str(identity)] == 'retain_native' else valid)
                for identity, stored, valid in zip(self.ids, self.last_stored, self.last_valid)}
        if any(start is not None for start in self.start_frames):
            value['point_start_frames'] = {str(identity): start for identity, start in zip(self.ids, self.start_frames)}
        return value


def trim_terminal_rows(path, ends):
    """Keep recoverable internal gaps, dropping each point's unaccepted tail once."""
    path = Path(path)
    temporary = path.with_name(path.name + '.retained')
    count = 0
    registrations, models = Counter(), Counter()
    try:
        with path.open(newline='') as source, temporary.open('w', newline='') as target:
            reader = csv.DictReader(source)
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                end = ends[str(row['point_id'])]
                if end is None or int(row['frame']) > end:
                    continue
                writer.writerow(row)
                count += 1
                if 'registration_status' in row:
                    registrations[row['registration_status'] or 'not_applicable'] += 1
                    if row['valid'] == '1' and row.get('motion_model'):
                        models[row['motion_model']] += 1
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return count, registrations, models


def apply_lifecycle(frames, point_ids, xy, visible, fps, reacquire_seconds=.5, anchors=None, *, start_frames=None,
                    point_modes=None):
    """Apply one shared final lifetime pass to native or manually edited geometry."""
    frames, xy, visible = np.asarray(frames), np.asarray(xy), np.asarray(visible, bool)
    if xy.shape != (len(frames), len(point_ids), 2) or visible.shape != xy.shape[:2] or not np.isfinite(xy).all():
        raise ValueError('Track lifetime needs finite frame-by-point XY and visibility arrays')
    resets = {}
    for identity, rows in (anchors or {}).items():
        if isinstance(rows, dict):
            for frame, value in rows.items():
                if value[2]:
                    resets.setdefault(int(frame), []).append(int(identity))
        else:
            for row in rows:
                if row.get('visible') is True:
                    resets.setdefault(int(row['frame']), []).append(int(identity))
    gate = TrackLifecycle(point_ids, fps, reacquire_seconds, start_frames=start_frames, point_modes=point_modes)
    accepted = np.empty_like(visible)
    for index, frame in enumerate(frames):
        accepted[index] = gate.step(int(frame), visible[index], resets.get(int(frame), ()))
    return accepted, gate.metadata()
