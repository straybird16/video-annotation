"""A process-local lease for optional GPU models shared by CLI/GUI entry points.

Owners implement idempotent ``_release_gpu_model()`` and reload lazily after
eviction. The registry is weak: keeping an idle GUI processor alive does not
require its model to remain resident. No device reset or other process is used.
"""
from contextlib import contextmanager
import gc
import sys
import threading
import traceback
import warnings
import weakref


_lock = threading.RLock()
_resident = None
_active = None
_depth = 0


def _collect(owner):
    """Collect released tensors before returning allocator blocks to CUDA."""
    gc.collect()
    torch = sys.modules.get('torch')
    cuda = getattr(torch, 'cuda', None)
    if cuda is None or not getattr(cuda, 'is_initialized', lambda: False)():
        return
    device = getattr(owner, 'device', None)
    if device is not None and str(device).startswith('cpu'):
        device = None
    try:
        cuda.synchronize(device)
    except (RuntimeError, AssertionError) as error:
        warnings.warn(f'CUDA synchronization during model cleanup failed: {error}', RuntimeWarning)
    try:
        cuda.empty_cache()
    except (RuntimeError, AssertionError) as error:
        warnings.warn(f'CUDA allocator cleanup failed: {error}', RuntimeWarning)


def release_model(owner):
    """Drop actual model/state references, then collect and clear CUDA cache.

    Safe for an already-evicted owner; closing one inactive tab does not evict
    the model used by another. Native sessions must be closed by the owner.
    """
    global _resident
    with _lock:
        owner._release_gpu_model()
        if _resident is not None and _resident() is owner:
            _resident = None
        _collect(owner)


@contextmanager
def model_lease(owner):
    """Serialize a complete inference operation and evict other model owners.

    Repeated operations by the same owner retain its weights. Hold the lease
    around a whole recurrent stream, not individual frames. Errors and
    cancellation release the failing owner before the caller can retry.
    """
    global _resident, _active, _depth
    with _lock:
        if _depth and _active is not owner:
            raise RuntimeError('A different GPU model operation is already active')
        previous = _resident() if _resident is not None else None
        if previous is not owner:
            if previous is not None:
                release_model(previous)
            else:
                _collect(owner)
            _resident = weakref.ref(owner)
        _active, _depth = owner, _depth + 1
        succeeded = False
        try:
            yield
            succeeded = True
        except BaseException as error:
            # Unwound native adapters can otherwise keep tensors alive through
            # the exception retained by a GUI result queue. Never swallow it.
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            _depth -= 1
            if not _depth:
                _active = None
            # Nested native calls must unwind/close their sessions while the
            # predictor still exists; only the outermost failing lease evicts.
            if not succeeded and not _depth:
                release_model(owner)
