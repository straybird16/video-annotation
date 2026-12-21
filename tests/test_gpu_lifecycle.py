"""Model-free GPU ownership checks: no Torch import, device or model needed."""
from concurrent.futures import CancelledError
import gc
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import weakref

from video_annotation.common import gpu_lifecycle as lifecycle
from video_annotation.rgb_tracking import workflow
from video_annotation.rgb_tracking.category_tracking import _release_point
from video_annotation.rgb_tracking.labeler import PointLabeler
from video_annotation.rgb_tracking.tapnextpp import Tracker


class TensorModel:
    pass


class Owner:
    device = 'cuda:0'

    def __init__(self, events, name):
        self.events, self.name = events, name
        self.model = self.state = None
        self.loads = 0

    def _release_gpu_model(self):
        self.events.append(f'release {self.name}')
        self.model = self.state = None

    def infer(self, *, error=None):
        with lifecycle.model_lease(self):
            if self.model is None:
                self.events.append(f'load {self.name}')
                self.loads += 1
                self.model = TensorModel()
            self.state = TensorModel()
            if error is not None:
                raise error


class StubTap(Tracker):
    """Exercise real TAP infer/close ownership without importing native Torch."""
    device = 'cuda:0'

    def __init__(self):
        self.model = None
        self.loads = 0
        self.reset()

    def _ensure_loaded(self):
        if self.model is None:
            self.loads += 1
            self.model = TensorModel()

    def _infer(self, frames, points_xy=None):
        self.state = TensorModel()
        return 'fake inference'


class GPULifecycleTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.cuda = SimpleNamespace(is_initialized=lambda: True,
            synchronize=lambda device=None: self.events.append('synchronize'),
            empty_cache=lambda: self.events.append('empty_cache'))
        self.torch_patch = patch.dict(sys.modules, {'torch': SimpleNamespace(cuda=self.cuda)})
        self.torch_patch.start()

    def tearDown(self):
        resident = lifecycle._resident() if lifecycle._resident is not None else None
        if resident is not None:
            lifecycle.release_model(resident)
        self.torch_patch.stop()

    def test_tap_sam_tap_drops_live_tensors_before_next_load(self):
        tap = StubTap()
        tap.infer([object()], [[1, 2]])
        model, state = weakref.ref(tap.model), weakref.ref(tap.state)
        sam = Owner(self.events, 'sam')
        sam.infer()
        self.assertIsNone(model())
        self.assertIsNone(state())
        self.assertIsNone(tap.model)
        sam_model = weakref.ref(sam.model)
        tap.infer([object()], [[1, 2]])
        self.assertIsNone(sam_model())
        self.assertEqual(tap.loads, 2)
        self.assertLess(self.events.index('release sam'), len(self.events)-1)

    def test_same_preview_owner_is_loaded_once(self):
        sam = Owner(self.events, 'sam')
        sam.infer()
        self.events.clear()
        sam.infer()
        self.assertEqual(sam.loads, 1)
        self.assertEqual(self.events, [])

    def test_release_precedes_collect_synchronize_and_allocator(self):
        first, second = Owner(self.events, 'tap'), Owner(self.events, 'sam')
        first.infer()
        old = weakref.ref(first.model)
        self.events.clear()
        def synchronized(device=None):
            self.assertIsNone(old())
            self.events.append('synchronize')
        self.cuda.synchronize = synchronized
        second.infer()
        self.assertEqual(self.events, ['release tap', 'synchronize', 'empty_cache', 'load sam'])
        self.cuda.synchronize = lambda device=None: None

    def test_errors_and_cancellation_release_and_keep_exception(self):
        for error in (ValueError('bad prompt'), RuntimeError('allocation failed'), CancelledError('cancelled')):
            owner = Owner(self.events, 'sam')
            with self.assertRaises(type(error)) as caught:
                owner.infer(error=error)
            self.assertIs(caught.exception, error)
            self.assertIsNone(owner.model)
            self.assertIsNone(owner.state)
            self.assertIsNone(lifecycle._resident)
            owner.infer()
            self.assertEqual(owner.loads, 2)

    def test_close_inactive_tab_does_not_evict_current_runtime(self):
        tap, sam = StubTap(), Owner(self.events, 'sam')
        tap.infer([object()], [[1, 2]])
        sam.infer()
        model = sam.model
        tap.close()
        self.assertIs(sam.model, model)
        self.assertIs(lifecycle._resident(), sam)

    def test_registry_is_weak_and_optional_torch_stays_unimported(self):
        with patch.dict(sys.modules, {'torch': None}):
            owner = Owner([], 'sam')
            owner.infer()
            weak = weakref.ref(owner)
            del owner
            gc.collect()
            self.assertIsNone(weak())
            self.assertIsNone(sys.modules['torch'])

    def test_whole_export_lease_rejects_nested_different_backend(self):
        tap, sam = StubTap(), Owner(self.events, 'sam')
        def export(*args, **kwargs):
            tap.infer([object()], [[1, 2]])
            with self.assertRaisesRegex(RuntimeError, 'different GPU model'):
                sam.infer()
            return {'output': 'fixture'}
        with patch.object(workflow, '_export_tracks', side_effect=export):
            result = workflow.export_tracks(None, None, 0, None, tap, batch_size=1)
        self.assertEqual(result, {'output': 'fixture'})
        self.assertEqual(tap.loads, 1)

    def test_nested_failure_closes_native_session_before_evicting_predictor(self):
        owner = Owner(self.events, 'sam')
        with self.assertRaisesRegex(ValueError, 'native failure'):
            with lifecycle.model_lease(owner):
                owner.model = TensorModel()
                try:
                    with lifecycle.model_lease(owner):
                        raise ValueError('native failure')
                finally:
                    self.assertIsNotNone(owner.model)
                    self.events.append('native session closed')
        self.assertIsNone(owner.model)
        self.assertLess(self.events.index('native session closed'), self.events.index('release sam'))

    def test_tap_reload_uses_original_checkpoint_and_configuration(self):
        calls = []
        native = SimpleNamespace(from_checkpoint=lambda *args, **kwargs:
            (calls.append((args, kwargs)) or SimpleNamespace(_model=TensorModel())))
        tracker = Tracker.__new__(Tracker)
        tracker.model = None
        tracker.checkpoint, tracker.device = 'weights.ckpt', 'cuda:0'
        tracker.resolution, tracker.compile_model = 512, False
        tracker.reset()
        with patch.dict(sys.modules, {'tapnet.tapnextpp.votsp2026.model': SimpleNamespace(TAPNextPP=native)}):
            with lifecycle.model_lease(tracker):
                tracker._ensure_loaded()
                tracker._ensure_loaded()
            tracker.close()
            with lifecycle.model_lease(tracker):
                tracker._ensure_loaded()
        self.assertEqual(calls, [(('weights.ckpt',), dict(device='cuda:0', input_resolution=512,
                                                       compile_model=False))] * 2)

    def test_point_switch_category_and_gui_close_drop_models(self):
        processor = workflow.Processor(backend='tapnextpp')
        tap = StubTap()
        tap.infer([object()], [[1, 2]])
        processor.tracker = tap
        processor.set_backend('klt-template')
        self.assertIsNone(tap.model)
        self.assertIsNone(processor.tracker)
        tap.infer([object()], [[1, 2]])
        processor.tracker = tap
        _release_point(processor)
        self.assertIsNone(tap.model)
        tap.infer([object()], [[1, 2]])
        processor.tracker = tap
        PointLabeler._close_point_runtimes(SimpleNamespace(processor=processor))
        self.assertIsNone(tap.model)

    def test_failed_point_processor_clears_cached_tab_runtime(self):
        processor = workflow.Processor(backend='tapnextpp')
        tap = StubTap()
        tap.infer([object()], [[1, 2]])
        processor.tracker = tap
        with patch.object(processor, '_process', side_effect=workflow.Cancelled('cancel')):
            with self.assertRaises(workflow.Cancelled):
                processor.process('fixture')
        self.assertIsNone(tap.model)
        self.assertIsNone(processor.tracker)
        self.assertFalse(processor._processing)


if __name__ == '__main__':
    unittest.main()
