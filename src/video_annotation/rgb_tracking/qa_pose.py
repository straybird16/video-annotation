"""Geometry-only pose preservation for source-video center corrections.

No image fitting is performed. A translated or interpolated warp remains an
estimate, with invalidated photometric confidence and explicit provenance.
"""
from bisect import bisect_left
import csv

import cv2
import numpy as np

from ..pose.geometric import local_pose, warp_points
from .track_pose import WARP_FIELDS, flag, number, pose_matrix

QA_POSE_FIELDS = ('homography_interpolated', 'source_fit_score', 'pose_source', 'pose_reason',
                  'homography_valid', 'fit_valid', 'rotation_fit_valid', 'rotation_unwrapped_degrees')


def _valid(matrix, query, radius):
    if matrix is None:
        return False
    denominator = float(matrix[2] @ np.r_[query, 1.])
    # Exact horizon exclusion on the reference circle; no arbitrary total-H bound.
    if abs(denominator) <= radius*np.linalg.norm(matrix[2, :2])+1e-9:
        return False
    try:
        return np.isfinite(local_pose(matrix, query)[1:]).all()
    except (ValueError, np.linalg.LinAlgError):
        return False


class PoseCorrections:
    def __init__(self, model, xy, visible, labels):
        self.model, self.xy, self.visible = model, xy, visible
        self.endpoints = {}
        self.indices = {}
        self.counts = dict(translated=0, interpolated=0)
        wanted = {identity for point, identity in enumerate(model.point_ids)
                  if np.any(visible[:, point] & (labels[:, point] != 'original'))}
        if not wanted or not model.pose_gap_frames:
            return
        with model.tracks.open(newline='') as stream:
            for row in csv.DictReader(stream):
                identity = int(row['point_id'])
                if identity not in wanted or not flag(row.get('visible')):
                    continue
                context = self.context(identity, row)
                if context is None:
                    continue
                query, radius, reference = context
                matrix = pose_matrix(row)
                if not _valid(matrix, query, radius):
                    continue
                frame = int(row['frame'])
                if not np.allclose(warp_points(matrix, [query])[0],
                                   [number(row.get('x')), number(row.get('y'))], atol=.05, rtol=0):
                    continue
                self.endpoints.setdefault(identity, []).append((frame, matrix, reference))
        self.indices = {identity: [item[0] for item in items] for identity, items in self.endpoints.items()}

    def context(self, identity, row):
        model = self.model
        point = model._point_index[identity]
        stored = model.metadata.get('pose_references', {}).get(str(identity), {})
        default = model.metadata.get('query_points_xy', [])
        fallback = (default[point] if point < len(default) else
                    model.original_xy[model.query_frames[point]-model.frames[0], point])
        query = np.array([number(row.get('pose_reference_x'), stored.get('query_xy', fallback)[0]),
                          number(row.get('pose_reference_y'), stored.get('query_xy', fallback)[1])])
        reference = (number(row.get('pose_reference_frame'), stored.get('frame', model.query_frames[point])),
                     *query)
        patches = model.metadata.get('query_patches', [])
        radius = float(patches[point].get('radius', 32)) if point < len(patches) else 32.
        return (query, radius, reference) if np.isfinite([*query, radius]).all() and radius > 0 else None

    def correct(self, identity, frame, row, target):
        # A newly visible manual center supplies no evidence for a warp.
        if not flag(row.get('visible')):
            return None
        context = self.context(identity, row)
        if context is None:
            return None
        query, radius, reference = context
        matrix = pose_matrix(row)
        if matrix is not None and not np.allclose(warp_points(matrix, [query])[0],
                [number(row.get('x')), number(row.get('y'))], atol=.05, rtol=0):
            matrix = None
        inferred = False
        if not _valid(matrix, query, radius):
            items = self.endpoints.get(identity, ())
            index = bisect_left(self.indices.get(identity, ()), frame)
            if not 0 < index < len(items):
                return None
            first, a, ref_a = items[index-1]
            last, b, ref_b = items[index]
            point = self.model._point_index[identity]
            interval = slice(first-self.model.frames[0], last-self.model.frames[0]+1)
            if (last-first > self.model.pose_gap_frames or reference != ref_a or ref_a != ref_b
                    or not self.model.original_visible[interval, point].all()
                    or not self.visible[interval, point].all()):
                return None
            control = query+radius*np.array([[-1.,0.], [0.,-1.], [1.,0.], [0.,1.]])
            alpha = (frame-first)/(last-first)
            offsets_a = warp_points(a, control)-warp_points(a, [query])[0]
            offsets_b = warp_points(b, control)-warp_points(b, [query])[0]
            offsets = (1-alpha)*offsets_a+alpha*offsets_b
            matrix = cv2.getPerspectiveTransform(control.astype(np.float32), offsets.astype(np.float32))
            inferred = True
        if not _valid(matrix, query, radius):
            return None
        matrix = matrix.copy()
        delta = np.asarray(target)-warp_points(matrix, [query])[0]
        matrix[:2] += delta[:, None]*matrix[2]
        if not _valid(matrix, query, radius):
            return None
        _, angle, scale = local_pose(matrix, query)
        values = dict(zip(WARP_FIELDS, map(float, matrix.ravel())))
        legacy = tuple(f'h{r}{c}' for r in range(3) for c in range(3))
        if all(row.get(key) not in ('', None) for key in legacy):
            values.update(zip(legacy, map(float, matrix.ravel())))
        values.update(pose_valid=1, homography_valid=1, rotation_valid=1, scale_valid=1,
                      rotation_degrees=angle, rotation_unwrapped_degrees=number(row.get('rotation_unwrapped_degrees'), angle),
                      scale=scale, similarity_scale=scale, circle_scale=scale,
                      fit_score='', fit_valid=0, rotation_fit_valid=0,
                      source_fit_score=row.get('fit_score', ''), homography_interpolated=int(inferred),
                      pose_source='qa_interpolated_support' if inferred else 'qa_center_translation',
                      pose_reason='geometry estimate; no image refit', pose_reference_frame=reference[0],
                      pose_reference_x=float(query[0]), pose_reference_y=float(query[1]))
        for xkey, ykey in (('circle_x', 'circle_y'), ('bbox_x', 'bbox_y'),
                           ('point_prediction_x', 'point_prediction_y')):
            if row.get(xkey) not in ('', None) and row.get(ykey) not in ('', None):
                values[xkey], values[ykey] = number(row[xkey])+delta[0], number(row[ykey])+delta[1]
        self.counts['interpolated' if inferred else 'translated'] += 1
        return values
