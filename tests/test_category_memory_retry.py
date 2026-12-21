"""Bounded categorized SAM fallback without model or GPU loading."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from video_annotation.mask_tracking.memory import MemoryLimitError
from video_annotation.rgb_tracking.category_tracking import CategoryProcessor
from video_annotation.rgb_tracking.workflow import Cancelled


class CategoryMemoryRetryTests(unittest.TestCase):
    def router(self, failures):
        router = CategoryProcessor.__new__(CategoryProcessor)
        router.sam_backend = 'sam31'
        router.sam_options = dict(temporal_window_frames=1024, state_device='cuda', objects_per_pass=1)
        calls, closed = [], []
        errors = iter(failures)
        def sam():
            options = deepcopy(router.sam_options)
            def process(*args, **kwargs):
                calls.append(options)
                error = next(errors, None)
                if error:
                    raise error
                return dict(output='saved')
            return SimpleNamespace(options=options, process=process, tracker=None)
        router._sam = sam
        router.close = lambda: closed.append(True)
        return router, calls, closed

    def run_object(self, router, **kwargs):
        return router._process_mask_with_retry(Path('clip.mp4'), {}, roi_id='point_7',
            force=False, progress=None, cancel=kwargs.get('cancel'))

    def test_memory_failure_halves_then_keeps_lower_setting_for_next_object(self):
        router, calls, closed = self.router([MemoryLimitError('VRAM guard'), None, None])
        result = self.run_object(router)
        self.run_object(router)
        self.assertEqual([x['temporal_window_frames'] for x in calls], [1024, 512, 512])
        self.assertEqual([x['state_device'] for x in calls], ['cuda']*3)
        self.assertEqual(len(closed), 1)
        self.assertEqual(len(result['memory_retries']), 1)
        self.assertEqual(result['memory_retries'][0]['retry_options']['temporal_window_frames'], 512)

    def test_native_oom_reaches_cpu_and_bounded_exhaustion(self):
        error = RuntimeError('CUDA out of memory')
        router, calls, closed = self.router([error]*6)
        with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
            self.run_object(router)
        self.assertEqual([(x['temporal_window_frames'], x['state_device']) for x in calls],
                         [(1024,'cuda'), (512,'cuda'), (256,'cuda'), (128,'cuda'),
                          (128,'cpu'), (64,'cpu')])
        self.assertEqual(len(closed), 5)

    def test_quality_error_and_cancellation_do_not_retry(self):
        for error in (ValueError('mask identity failed'), RuntimeError('bad device operation'), Cancelled('cancelled')):
            with self.subTest(error=str(error)):
                router, calls, closed = self.router([error])
                with self.assertRaises(type(error)):
                    self.run_object(router)
                self.assertEqual(len(calls), 1)
                self.assertFalse(closed)

    def test_cancel_before_retry_stops_before_next_inference(self):
        router, calls, closed = self.router([MemoryError('allocation')])
        with self.assertRaises(Cancelled):
            self.run_object(router, cancel=Mock(side_effect=[False, True]))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(closed), 1)


if __name__ == '__main__':
    unittest.main()
