"""Stable source identities, independent of queue roots and launch directories."""
from pathlib import Path


def video_key(video):
    """Keep the exact RGB-relative path, including filename and extension.

    Sources elsewhere under workspace data use a distinct ``_data/`` namespace.
    Resolve against the same workspace contract as the tracking entry points.
    """
    from ..rgb_tracking import tapnextpp
    video = tapnextpp.contained_path(video, 'data')
    rgb = (tapnextpp.ROOT / 'data/videos/rgb').resolve()
    if video.is_relative_to(rgb):
        return video.relative_to(rgb)
    return Path('_data') / video.relative_to((tapnextpp.ROOT / 'data').resolve())
