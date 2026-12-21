"""Bounded source-pixel smoothing shared by mask QA and box overlays."""

import numpy as np


def blend_boxes(box, neighbor_mean, image_size):
    """Conservative XYWH update for a box or an array of boxes."""
    box = np.asarray(box, dtype=float)
    limit = np.minimum(2., .1 * box[..., [2, 3, 2, 3]])
    result = box + np.clip(.25 * (neighbor_mean - box), -limit, limit)
    result[..., 2:] = np.minimum(result[..., 2:], image_size)
    result[..., :2] = np.clip(result[..., :2], 0., image_size - result[..., 2:])
    return result
