"""Native frame-provider contracts without Torch, models or GPU allocations."""
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from video_annotation.mask_tracking.backends import (Backend, BoundedImageFrameLoader,
    SAM31_FRAME_CACHE, _bounded_sam31_frames)


class Tensor(np.ndarray):
    def to(self, dtype):
        return np.asarray(self, dtype=dtype).view(type(self))


class BoundedFrameTests(unittest.TestCase):
    def native(self):
        calls = []
        def load(path, size):
            index = int(Path(path).stem)
            calls.append(index)
            value = np.full((3, size, size), (index+3)/31, np.float32).view(Tensor)
            return value, 720, 1280
        torch = SimpleNamespace(float16=np.float16,
            tensor=lambda value, dtype: np.array(value, dtype=dtype).view(Tensor),
            stack=lambda values: np.stack(values), device=lambda value: value)
        return SimpleNamespace(torch=torch, _load_img_as_tensor=load, IMAGE_EXTS=['.jpg']), calls

    def test_exact_native_normalization_and_bounded_eviction(self):
        native, calls = self.native()
        loader = BoundedImageFrameLoader([f'{i:06d}.jpg' for i in range(100)], 4,
                                        (.5, .4, .3), (.2, .3, .4), native)
        expected = np.full((3, 4, 4), 3/31, np.float32).astype(np.float16)
        expected -= np.array([.5, .4, .3], np.float16)[:, None, None]
        expected /= np.array([.2, .3, .4], np.float16)[:, None, None]
        np.testing.assert_array_equal(loader[0], expected)
        self.assertEqual(calls, [0])
        first = weakref.ref(loader[0])
        for index in range(1, 20):
            loader[index]
            self.assertLessEqual(len(loader.cache), SAM31_FRAME_CACHE)
        self.assertIsNone(first())  # Evicted frame tensors are actually released.
        loader[0]
        self.assertEqual(calls[-1], 0)
        self.assertEqual(loader.shape, (100, 3, 4, 4))
        self.assertEqual(loader.device, 'cpu')
        self.assertIs(loader.to('cuda'), loader)
        self.assertEqual(loader[np.array([0])].shape, (1, 3, 4, 4))
        self.assertEqual((loader.video_height, loader.video_width), (720, 1280))

    def test_hook_is_resource_scoped_and_restored_after_failure(self):
        native, calls = self.native()
        original = Mock(return_value=('other resource', 10, 20))
        native.load_video_frames_from_image_folder = original
        package, model = ModuleType('sam3'), ModuleType('sam3.model')
        model.io_utils = native
        package.model = model
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {'sam3': package, 'sam3.model': model}):
            folder = Path(directory)
            for index in range(12):
                (folder/f'{index:06d}.jpg').touch()
            with self.assertRaisesRegex(RuntimeError, 'session failed'):
                with _bounded_sam31_frames(folder):
                    provider, h, w = native.load_video_frames_from_image_folder(
                        str(folder), 4, True, (.5,)*3, (.5,)*3, False)
                    self.assertIsInstance(provider, BoundedImageFrameLoader)
                    self.assertEqual((h, w), (720, 1280))
                    self.assertEqual(calls, [0])
                    self.assertEqual(native.load_video_frames_from_image_folder(
                        str(folder/'other'), 4, True, (.5,)*3, (.5,)*3, False)[0], 'other resource')
                    raise RuntimeError('session failed')
            self.assertIs(native.load_video_frames_from_image_folder, original)
            self.assertEqual(original.call_count, 1)

    def test_admission_budgets_cache_not_entire_video(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'weights.pt'; checkpoint.touch()
            backend = Backend('sam31', checkpoint)
            backend._torch = SimpleNamespace()
            with patch.object(backend, '_check_memory', return_value={}) as check:
                backend.preflight(10000)
            required = check.call_args.kwargs['required_ram']
            self.assertEqual(required, backend._frame_ram(SAM31_FRAME_CACHE))
            self.assertEqual(check.call_args.kwargs['required_vram'], 0)
            self.assertLess(backend._frame_ram(SAM31_FRAME_CACHE), 100*1024**2)
            self.assertEqual(backend.memory.ram_reserve_gb, 4.)
            self.assertIn('1024-frame sessions', backend.capabilities['video_memory'])


    def test_cuda_history_uses_runtime_guards_not_full_session_projection(self):
        from video_annotation.mask_tracking.memory import GIB
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'weights.pt'
            checkpoint.write_bytes(b'x')
            backend = Backend('sam31', checkpoint)
            cuda = SimpleNamespace(mem_get_info=Mock(return_value=(22*GIB, 24*GIB)), empty_cache=Mock())
            backend._torch = SimpleNamespace(cuda=cuda)
            with patch('video_annotation.mask_tracking.memory.available_ram', return_value=10*GIB), \
                 patch.object(backend, '_check_memory', wraps=backend._check_memory) as check:
                backend.preflight(10000)
            self.assertEqual(check.call_args.kwargs['required_vram'], 1)
            self.assertLess(check.call_args.kwargs['required_ram'], 100*1024**2)
            cuda.mem_get_info.assert_called_once_with('cuda')
            cuda.empty_cache.assert_not_called()
            backend.close()

    def test_cpu_history_keeps_planning_allowance_with_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'weights.pt'
            checkpoint.touch()
            backend = Backend('sam31', checkpoint, state_device='cpu', temporal_window_frames=128)
            backend._torch = SimpleNamespace()
            with patch.object(backend, '_check_memory', return_value={}) as check:
                backend.preflight(10000)
            self.assertEqual(check.call_args.kwargs['required_ram'], backend._frame_ram(128) + 128*32*1024**2)
            backend.close()

    def test_sam21_admission_counts_complete_float32_image_stack(self):
        backend = Backend('sam21', device='cpu')
        self.assertEqual(backend.temporal_window_frames, 0)
        self.assertEqual(backend._frame_ram(10000), (10000+2)*3*1024**2*4)
        backend._predictor = SimpleNamespace(image_size=512)
        self.assertEqual(backend._frame_ram(7), (7+2)*3*512**2*4)
        backend.close()

    def test_sam21_ten_thousand_frame_admission_refuses_before_loading(self):
        from video_annotation.mask_tracking.memory import GIB, MemoryLimitError
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'weights.pt'
            checkpoint.touch()
            backend = Backend('sam21', checkpoint, device='cpu')
            with patch('video_annotation.mask_tracking.memory.available_ram', return_value=32*GIB), \
                 patch.object(backend, '_load') as load, \
                 self.assertRaisesRegex(MemoryLimitError, 'RAM guard stopped frame/model admission'):
                backend.preflight(10000)
            load.assert_not_called()
            self.assertFalse(backend.loaded)
            self.assertEqual(backend.load_count, 0)


if __name__ == '__main__':
    unittest.main()
