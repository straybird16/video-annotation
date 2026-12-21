"""Bounded SAM sessions, handoff provenance and cleanup; no model or CUDA."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.mask_tracking.backends import Backend, MaskResult, _handoff_prompt
from video_annotation.mask_tracking.workflow import options_for


class SessionBackend(Backend):
    def __init__(self, **kwargs):
        super().__init__('sam31', **kwargs)
        self.calls, self.active, self.completed, self.evictions = [], 0, 0, 0
        self.fail_seam = self.empty_boundary = False

    def _track_native(self, resource_path, reference_frame, prompt, max_frames=None,
                      direction='forward', *, cancel=None, progress=None):
        self.assert_idle()
        self.active += 1
        files = sorted(resource_path.glob('*.jpg'))
        indices = [int(p.resolve().stem) for p in files]
        self.calls.append((indices, reference_frame, direction, prompt))
        order = [reference_frame]+list(range(reference_frame+1, len(files)))
        if direction == 'both':
            order += list(range(reference_frame-1, -1, -1))
        try:
            for index in order:
                if cancel is not None and cancel.is_set():
                    raise CancelledError('cancelled')
                mask = np.zeros(getattr(self, 'mask_shape', (8, 8)), bool)
                mask[2:6, 2:6] = True
                if getattr(self, 'small_component', False):
                    mask[-1, -1] = True
                if self.fail_seam and len(self.calls) == 2 and index == reference_frame:
                    mask[:] = False
                    mask[:2, :2] = True
                if self.empty_boundary and len(self.calls) == 1 and index == len(files)-1:
                    mask[:] = False
                yield MaskResult(index, {7: mask}, {7: .9})
        finally:
            self.active -= 1
            self.completed += 1

    def assert_idle(self):
        if self.active:
            raise AssertionError('Previous native session is still alive')

    def _release_gpu_model(self):
        self.evictions += 1
        super()._release_gpu_model()


class TemporalWindowsTests(unittest.TestCase):
    @contextmanager
    def frames(self, count):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for index in range(count):
                (folder/f'{index:06d}.jpg').touch()
            with patch('video_annotation.mask_tracking.backends._prepared_directory',
                       side_effect=lambda value: (Path(value), len(list(Path(value).glob('*.jpg'))), (8, 8))), \
                 patch('video_annotation.mask_tracking.backends.gc.collect'):
                yield folder

    def prompt(self, seed=None):
        item = {'object_id': 7, 'points_xy': [[3, 3]], 'point_labels': [1]}
        return [{**item, 'frame_index': seed}] if seed is not None else item

    def test_shared_defaults_and_validation(self):
        defaults = options_for('sam31')
        self.assertEqual([defaults[key] for key in ('state_device', 'objects_per_pass',
            'temporal_window_frames', 'ram_reserve_gb', 'vram_reserve_gb')], ['cuda', 1, 1024, 4., 2.])
        self.assertEqual(options_for('sam31', {'temporal_window_frames': 0})['temporal_window_frames'], 0)
        self.assertEqual(Backend('sam31').state_device, 'cuda')
        self.assertEqual(Backend('sam31').temporal_window_frames, 1024)
        self.assertEqual(options_for('sam31', {'state_device': 'cpu'})['state_device'], 'cpu')
        self.assertEqual(options_for('sam21')['state_device'], 'cuda')
        self.assertEqual(options_for('sam21')['temporal_window_frames'], 0)
        self.assertEqual(options_for('sam21', {'device': 'cpu'})['state_device'], 'cpu')
        for value in (1, -1, True, 2.5):
            with self.assertRaises(ValueError):
                options_for('sam31', {'temporal_window_frames': value})
        for value in (0, 1.01, float('nan'), True):
            with self.assertRaises(ValueError):
                options_for('sam31', {'handoff_min_iou': value})

    def test_forward_coverage_checked_overlap_and_model_reuse(self):
        backend = SessionBackend(temporal_window_frames=4)
        with self.frames(10) as folder:
            results = list(backend.track(folder, 0, self.prompt()))
        self.assertEqual([r.frame_index for r in results], list(range(10)))
        self.assertEqual([call[0] for call in backend.calls], [list(range(4)), list(range(3, 7)), list(range(6, 10))])
        self.assertEqual(backend.completed, 3)
        self.assertEqual(backend.active, 0)
        seams = backend.last_tracking['handoffs']
        self.assertEqual([s['frame_index'] for s in seams], [3, 6])
        self.assertTrue(all(s['observed_seed_iou'] == 1. for s in seams))
        self.assertEqual(seams[0]['mask_sha256'], hashlib.sha256(results[3].masks[7].tobytes()).hexdigest())
        # No model destruction/reload between successful bounded sessions.
        self.assertEqual(backend.evictions, 0)
        backend.close()

    def test_both_directions_restart_at_original_late_reference(self):
        backend = SessionBackend(temporal_window_frames=4)
        with self.frames(12) as folder:
            results = list(backend.track(folder, 7, self.prompt(seed=7), direction='both'))
        self.assertEqual(len(results), 12)
        self.assertEqual({r.frame_index for r in results}, set(range(12)))
        self.assertEqual([r.frame_index for r in results[:5]], list(range(7, 12)))
        backwards = [s for s in backend.last_tracking['sessions'] if s['direction'] == 'backward']
        self.assertEqual(backwards[0]['seed_frame'], 7)
        self.assertEqual(backend.calls[2][3]['points_xy'].tolist(), [[3., 3.]])
        backend.close()

    def test_late_forward_start_is_untracked_before_original_reference(self):
        backend = SessionBackend(temporal_window_frames=4)
        with self.frames(10) as folder:
            results = list(backend.track(folder, 0, self.prompt(seed=5)))
        self.assertEqual([r.frame_index for r in results], list(range(10)))
        self.assertTrue(all(not r.masks for r in results[:5]))
        self.assertEqual(backend.calls[0][0], [5, 6, 7, 8])
        backend.close()

    def test_empty_boundary_terminates_unverified_tail_without_extra_session(self):
        backend = SessionBackend(temporal_window_frames=4)
        backend.empty_boundary = True
        with self.frames(10) as folder:
            results = list(backend.track(folder, 0, self.prompt()))
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual([r.frame_index for r in results], list(range(10)))
        self.assertTrue(all(not r.masks for r in results[4:]))
        ending = backend.last_tracking['terminations'][0]
        self.assertEqual(ending['untracked_interval'], [4, 10])
        self.assertEqual(ending['reason'], 'empty_handoff_mask')
        self.assertIn('unverified', ending['tail_policy'])
        backend.close()

    def test_bad_nonempty_handoff_releases_model_and_closes_session(self):
        backend = SessionBackend(temporal_window_frames=4)
        backend.fail_seam = True
        backend._predictor = object()
        with self.frames(10) as folder, self.assertRaisesRegex(RuntimeError, 'handoff failed'):
            list(backend.track(folder, 0, self.prompt()))
        self.assertFalse(backend.loaded)
        self.assertEqual(backend.active, 0)
        self.assertEqual(backend.completed, 2)

    def test_early_generator_close_closes_window_and_releases_model(self):
        backend = SessionBackend(temporal_window_frames=4)
        backend._predictor = object()
        with self.frames(10) as folder:
            stream = backend.track(folder, 0, self.prompt())
            next(stream)
            stream.close()
        self.assertEqual(backend.active, 0)
        self.assertFalse(backend.loaded)

    def test_ten_thousand_frames_bound_session_lengths_and_metadata(self):
        backend = SessionBackend()
        with self.frames(10000) as folder:
            frames = sum(1 for _ in backend.track(folder, 0, self.prompt()))
        self.assertEqual(frames, 10000)
        self.assertEqual(len(backend.calls), 10)
        self.assertLessEqual(max(len(call[0]) for call in backend.calls), 1024)
        self.assertEqual(len(backend.last_tracking['handoffs']), 9)
        self.assertEqual(backend.completed, 10)
        backend.close()

    def test_handoff_clicks_stay_inside_mask_with_same_object_id(self):
        mask = np.zeros((8, 8), bool)
        mask[1:3, 1:3] = True
        mask[4:7, 4:7] = True
        prompt = _handoff_prompt(mask, 7)
        self.assertEqual(prompt['object_id'], 7)
        self.assertEqual(len(prompt['points_xy']), 2)
        for x, y in prompt['points_xy'].astype(int):
            self.assertTrue(mask[y, x])

    def test_export_preserves_pre_cleanup_handoff_asset_and_rolls_back_failed_seam(self):
        from tests._fixtures import make_video
        from video_annotation.common.frame_reader import close_frame_readers
        from video_annotation.mask_tracking.annotations import MaskController
        from video_annotation.mask_tracking.workflow import Processor
        from video_annotation.rgb_tracking.tapnextpp import ROOT

        class ExportBackend(SessionBackend):
            mask_shape = (48, 64)
            small_component = True
            def preflight(self, count): return {}
            def provenance(self): return {'checkpoint': 'fixture'}
            def preview(self, frame, prompt, **kwargs):
                mask = np.zeros(self.mask_shape, bool)
                mask[2:6, 2:6] = True
                return MaskResult(0, {7: mask}, {7: .9})

        self.addCleanup(close_frame_readers)
        with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory, \
             tempfile.TemporaryDirectory(dir=ROOT/'outputs') as output:
            data, output = Path(directory), Path(output)
            video = make_video(data/'clip.mp4', count=10)
            controller = MaskController([video], frame=0, source_root=data)
            controller.edit(self.prompt())
            reference = controller.current_reference()
            processor = Processor('sam31', {'temporal_window_frames': 4},
                backend_factory=lambda name, **kwargs: ExportBackend(**kwargs))
            paths = {'tracks': data/'prediction/track', 'overlay': output/'unused.mp4',
                     'profile': output/'profile.json'}
            with patch.object(processor, '_identity', return_value=['fixture', None]), \
                 patch('video_annotation.mask_tracking.workflow.artifact_paths', return_value=paths):
                result = processor.process(video, reference)
                folder = Path(result['output'])
                metadata_bytes = (folder/'metadata.json').read_bytes()
                metadata = json.loads(metadata_bytes)
                seam = metadata['temporal_sessions'][0]['handoffs'][0]
                self.assertEqual(seam['frame_index'], 3)
                with np.load(folder/seam['mask_asset']['path']) as asset:
                    saved = asset['mask'].copy()
                    self.assertEqual(int(saved.sum()), 17)
                    self.assertEqual(int(asset['object_id']), 7)
                self.assertEqual(seam['mask_sha256'], hashlib.sha256(saved.tobytes()).hexdigest())
                with np.load(folder/'000003.npz') as cleaned:
                    self.assertEqual(int(cleaned['out_binary_masks'].sum()), 16)
                stored_reference = json.loads((folder/'reference.json').read_text())
                self.assertEqual(stored_reference['frame'], 0)
                self.assertEqual(stored_reference['prompt'], self.prompt())
                processor.tracker.calls.clear()
                processor.tracker.fail_seam = True
                with self.assertRaisesRegex(RuntimeError, 'handoff failed'):
                    processor.process(video, reference, force=True)
                self.assertEqual((folder/'metadata.json').read_bytes(), metadata_bytes)
                self.assertEqual(list(folder.parent.glob('.track-*')), [])


if __name__ == '__main__':
    unittest.main()
