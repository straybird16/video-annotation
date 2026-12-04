"""Small per-point labels shared by references and category-based tracking."""
from copy import deepcopy

import numpy as np


POINT_CATEGORIES = ('unassigned', 'planar', 'physical', 'object_center')
PREFERRED_TRACKERS = ('auto', 'klt-template', 'tapnextpp', 'sam')


def normalize_point_labels(labels, count):
    """Validate aligned labels; legacy references remain explicitly unassigned."""
    if labels is None:
        labels = [{} for _ in range(count)]
    if not isinstance(labels, list) or len(labels) != count:
        raise ValueError('Point labels must contain one category/properties object per point')
    normalized = []
    for value in labels:
        if not isinstance(value, dict) or set(value) - {'category', 'properties', 'preferred_tracker'}:
            raise ValueError('Each point label accepts only category, properties and preferred_tracker')
        category = value.get('category', 'unassigned')
        if category not in POINT_CATEGORIES:
            raise ValueError('Point category must be unassigned, planar, physical or object_center')
        properties = value.get('properties', [])
        if not isinstance(properties, list) or any(not isinstance(item, str) or not item.strip()
                                                   for item in properties):
            raise ValueError('Point properties must be a list of nonempty strings')
        label = {'category': category, 'properties': sorted({item.strip() for item in properties})}
        preferred = value.get('preferred_tracker')
        if preferred is not None and preferred != 'auto':
            if not isinstance(preferred, str) or preferred not in PREFERRED_TRACKERS:
                raise ValueError('Preferred tracker must be auto, klt-template, tapnextpp or sam')
            if (category == 'object_center' and preferred != 'sam' or
                    category in ('planar', 'physical') and preferred == 'sam'):
                raise ValueError('Object centers use SAM; planar/physical points use KLT-template or TAPNext++')
            label['preferred_tracker'] = preferred
        normalized.append(label)
    return normalized


def preferred_tracker(label, sam_backend='sam31'):
    """Resolve the execution backend independently from the semantic category."""
    label = normalize_point_labels([label], 1)[0]
    if label['category'] == 'unassigned':
        return None
    selected = label.get('preferred_tracker')
    if selected == 'sam' or label['category'] == 'object_center':
        return sam_backend
    return selected or {'planar': 'klt-template', 'physical': 'tapnextpp'}[label['category']]


def category_indices(reference, category):
    """Return reference-list indices without changing stable point IDs."""
    if category not in POINT_CATEGORIES:
        raise ValueError(f'Unknown point category: {category}')
    labels = normalize_point_labels(reference.get('point_labels'), len(reference['points_xy']))
    return [index for index, label in enumerate(labels) if label['category'] == category]


def subset_reference(reference, indices):
    """Select complete point queries; large source masks remain immutable/shared."""
    count = len(reference['points_xy'])
    indices = list(indices)
    if (not indices or len(indices) != len(set(indices)) or
            any(isinstance(index, bool) or not isinstance(index, (int, np.integer)) or
                not 0 <= index < count for index in indices)):
        raise ValueError('Select distinct existing reference point indices')
    labels = normalize_point_labels(reference.get('point_labels'), count)
    result = dict(reference)
    for key in ('points_xy', 'point_ids', 'point_frames', 'patches'):
        if key in reference:
            result[key] = [reference[key][index] for index in indices]
    if 'point_ids' not in result:
        result['point_ids'] = [int(index) for index in indices]
    if 'point_frames' not in result:
        result['point_frames'] = [reference['frame']] * len(indices)
    result['frame'] = min(result['point_frames'])
    result['point_labels'] = [deepcopy(labels[index]) for index in indices]
    return result
