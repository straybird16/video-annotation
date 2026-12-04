"""Bounded, display-oriented source-frame reads for interactive views only."""
from collections import OrderedDict
from pathlib import Path
import threading

import cv2

from .video import probe_video


class FrameReader:
    """Reuse a decoder; seek for large jumps rather than decoding from frame zero.

    Tracking keeps its deterministic sequential stream. This cache is only for
    annotation/review. Unsupported reported seeks fall back to sequential grabs.
    Returned arrays are shared read-only source images; overlays must copy them.
    """

    def __init__(self, video, source=None, capacity=6, forward_limit=8):
        self.video = Path(video).resolve()
        self.source = source or probe_video(self.video)[0]
        self.capacity, self.forward_limit = max(1, capacity), max(0, forward_limit)
        self.frames = OrderedDict()
        self.capture = None
        self.position = 0
        self.lock = threading.RLock()

    def _open(self):
        from ..rgb_tracking.video_geometry import display_rotation
        if self.capture is not None:
            self.capture.release()
        threads = getattr(cv2, 'CAP_PROP_N_THREADS', None)
        try:
            cap = (cv2.VideoCapture(str(self.video), cv2.CAP_FFMPEG, [threads, 2])
                   if threads is not None else cv2.VideoCapture(str(self.video)))
        except (TypeError, cv2.error):
            cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f'Cannot open video: {self.video}')
        disabled = cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if display_rotation(self.source) and (not disabled or cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 0):
            cap.release()
            raise ValueError('Video backend cannot disable autorotation')
        self.capture, self.position = cap, 0

    def get(self, frame):
        if isinstance(frame, bool) or int(frame) != frame or not 0 <= frame < self.source['number_of_frames']:
            raise ValueError('Source frame is outside the video')
        frame = int(frame)
        with self.lock:
            if frame in self.frames:
                self.frames.move_to_end(frame)
                return self.frames[frame]
            if self.capture is None:
                self._open()
            if frame < self.position or frame-self.position > self.forward_limit:
                seeked = self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                reported = self.capture.get(cv2.CAP_PROP_POS_FRAMES)
                if seeked and abs(reported-frame) < .25:
                    self.position = frame
                else:
                    self._open()
            while self.position < frame:
                if not self.capture.grab():
                    raise ValueError(f'Cannot decode source frame {frame}')
                self.position += 1
            ok, image = self.capture.read()
            if not ok:
                raise ValueError(f'Cannot decode source frame {frame}')
            self.position = frame+1
            from ..rgb_tracking.video_geometry import orient_frame
            image = orient_frame(image, self.source)
            if image.shape[:2] != (self.source['height'], self.source['width']):
                raise ValueError('Decoded frame differs from displayed source geometry')
            image.flags.writeable = False
            self.frames[frame] = image
            while len(self.frames) > self.capacity:
                self.frames.popitem(last=False)
            return image

    def close(self):
        with self.lock:
            self.frames.clear()
            if self.capture is not None:
                self.capture.release()
                self.capture = None


_readers = OrderedDict()
_lock = threading.RLock()


def read_video_frame(video, frame, source=None):
    """Small shared pool, invalidated when the underlying file changes."""
    video = Path(video).resolve()
    stat = video.stat()
    key = (video, stat.st_size, stat.st_mtime_ns)
    with _lock:
        if key not in _readers:
            _readers[key] = FrameReader(video, source)
        _readers.move_to_end(key)
        while len(_readers) > 2:
            _, removed = _readers.popitem(last=False)
            removed.close()
        return _readers[key].get(frame)


def close_frame_readers():
    with _lock:
        for reader in _readers.values():
            reader.close()
        _readers.clear()
