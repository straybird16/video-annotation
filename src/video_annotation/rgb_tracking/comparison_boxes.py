"""Full-source-rate visible boxes used by comparison exports and rendering."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common.box_geometry import blend_boxes
from .jump_guard import acceleration_cutoff
from .render import _object_box_groups
from .track_pose import flag, number


MAX_ACCELERATION = 60.


def _geometry_groups(path, identity):
    """Standalone SAM geometry CSVs store validity and the box for one object."""
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if flag(row.get('valid')):
                box = np.array([number(row.get('bbox_' + axis)) for axis in 'xywh'])
                if np.isfinite(box).all() and min(box[2:]) > 0:
                    yield int(row['frame']), {identity: (box, 'mask')}


def _pins(metadata, policy, identity):
    ids = metadata['point_ids']
    starts = metadata.get('query_frames')
    query = starts[ids.index(identity)] if starts else metadata.get('query_frame')
    pinned = {int(query)} if query is not None else set()
    pinned.update(map(int, policy.get('pinned_frames', {}).get(str(identity), ())))
    edits = metadata.get('manual_edits') or metadata.get('qa_anchor_provenance') or {}
    pinned.update(int(anchor['frame']) for anchor in edits.get('anchors', {}).get(str(identity), []))
    pinned.update(map(int, edits.get('box_anchors', {}).get(str(identity), {})))
    return pinned


def comparison_boxes(path, metadata, labels, width, height, *, limit=None, cancel=None):
    """Return visible frame -> ID -> XYWH and an audit, without editing source samples.

    A guard evaluates the box center on consecutive original-frame observations.
    The first violation permanently ends that unreviewed track before the bad row.
    The optional three-frame filter operates on retained boxes of the same type.
    """
    objects = {ident for ident, category in labels.items() if category == 'object_center'}
    policy = metadata.get('comparison_bbox_policy') or {}
    guarded_ids = set(map(int, policy.get('guard_ids', objects))) if policy.get('guard') else set()
    smooth = bool(policy.get('smooth'))
    report = dict(max_acceleration_px_per_frame2=MAX_ACCELERATION, cutoff='first violation exclusive',
                  center='bbox_xywh top-left plus half width/height',
                  smoothing='source-frame radius 1, 25% neighbor-mean XYWH blend bounded to min(2px, 10% axis size)',
                  continuity='consecutive visible source frames; smoothing also requires matching geometry type',
                  tracks={})
    if not objects:
        return {}, report
    if metadata.get('comparison_geometry'):
        if len(objects) != 1:
            raise ValueError('A standalone mask geometry table must have one object ID')
        groups = _geometry_groups(Path(path), next(iter(objects)))
    else:
        groups = _object_box_groups(Path(path), objects, with_geometry=True)
    observations = defaultdict(list)
    for frame, frame_boxes in groups:
        if limit is not None and frame >= limit:
            break
        if cancel and cancel():
            raise InterruptedError('Box preparation cancelled')
        for identity, (box, kind) in frame_boxes.items():
            observations[identity].append((frame, box, kind))

    output = defaultdict(dict)
    size = np.array([width, height])
    for identity in sorted(objects):
        rows = observations[identity]
        pinned = _pins(metadata, policy, identity)
        info = dict(guard=identity in guarded_ids, smooth=smooth, pinned_frames=sorted(pinned),
                    input_boxes=len(rows), retained_boxes=0, smoothed_boxes=0, cutoff=None)
        report['tracks'][str(identity)] = info
        if not rows:
            continue
        frames, boxes, kinds = map(np.asarray, zip(*rows))
        if np.any(np.diff(frames) <= 0):
            raise ValueError(f'Out-of-order box observations for ID {identity} in {path}')
        if identity in guarded_ids:
            cutoff = acceleration_cutoff(frames, boxes[:, :2] + boxes[:, 2:]/2,
                                         np.ones(len(rows), dtype=bool), MAX_ACCELERATION)
            if cutoff:
                end = cutoff['index']
                frames, boxes, kinds = frames[:end], boxes[:end], kinds[:end]
                info['cutoff'] = {k: v for k, v in cutoff.items() if k != 'index'}
        if smooth and len(frames) >= 3:
            # Absences and representation changes pin both neighboring endpoints.
            pair = (np.diff(frames) == 1) & (kinds[1:] == kinds[:-1])
            middle = np.flatnonzero(pair[:-1] & pair[1:] & ~np.isin(frames[1:-1], list(pinned))) + 1
            if middle.size:
                mean = (boxes[middle-1] + boxes[middle] + boxes[middle+1])/3
                candidates = blend_boxes(boxes[middle], mean, size)
                info['smoothed_boxes'] = int(np.any(np.abs(candidates-boxes[middle]) > 1e-9, axis=1).sum())
                boxes[middle] = candidates
        info['retained_boxes'] = len(frames)
        for frame, box in zip(frames, boxes):
            output[int(frame)][identity] = box
    return dict(output), report
