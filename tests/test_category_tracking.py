"""Category routing and export composition with model-free adapters."""
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.common.source_paths import video_key
from video_annotation.rgb_tracking.category_tracking import CategoryProcessor, normalize_options
from video_annotation.rgb_tracking.category_tracking import select_ready_references
from video_annotation.rgb_tracking.render import point_groups
from video_annotation.rgb_tracking.tapnextpp import ROOT, write_json
from video_annotation.rgb_tracking.workflow import WARP_COLUMNS
from video_annotation.rgb_tracking.workflow import Cancelled
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE
from video_annotation.rgb_tracking.track_json import materialize_tracks


class FakePoints:
    def __init__(self, folder, events):
        self.folder, self.events = folder, events
        self.backend = 'klt-template'
        self.backend_options = dict(motion_model='adaptive', patch_radius=12)
        self.source_root = folder
        self.reacquire_seconds, self.max_frames = .5, None
        self.tracker = self.provenance = self.loaded_identity = None
        self.runs = []

    def set_backend(self, name, options=None):
        self.backend, self.backend_options = name, options or {}
        self.tracker = self.provenance = self.loaded_identity = None

    def paths_for(self, video):
        return dict(tracks=self.folder/'models'/video.name/self.backend/'points.csv')

    def process(self, video, reference, **kwargs):
        self.events.append((self.backend, video.name, reference['point_ids']))
        self.runs.append(dict(backend=self.backend, point_ids=list(reference['point_ids']),
                              options=dict(self.backend_options)))
        output = self.paths_for(video)['tracks']
        output.parent.mkdir(parents=True, exist_ok=True)
        fields = ['frame', 'point_id', 'x', 'y', 'visible', 'visibility_logit' if self.backend == 'tapnextpp' else 'quality_score']
        if self.backend != 'tapnextpp':
            fields += ['pose_valid', 'rotation_valid', 'scale_valid', 'rotation_degrees', 'scale', *WARP_COLUMNS,
                       'raw_x', 'raw_y', 'center_smoothed']
        with output.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for frame in range(reference['frame'], 5):
                for identity, start, xy in zip(reference['point_ids'], reference['point_frames'], reference['points_xy']):
                    if frame < start:
                        continue
                    row = dict(frame=frame, point_id=identity, x=xy[0]+frame-start, y=xy[1], visible=1)
                    row[fields[5]] = .95
                    if self.backend != 'tapnextpp':
                        matrix = np.eye(3); matrix[0, 2] = frame-start
                        row.update(zip(WARP_COLUMNS, matrix.ravel()))
                        row.update(pose_valid=1, rotation_valid=1, scale_valid=1, rotation_degrees=0., scale=1.,
                                   raw_x=float(row['x'])+.1, raw_y=row['y'], center_smoothed=1)
                    writer.writerow(row)
        write_json(output.with_suffix('.json'), dict(point_ids=reference['point_ids'], query_frame=reference['frame'],
            query_frames=reference['point_frames'], track_policy=dict(point_end_frames={str(i): 4 for i in reference['point_ids']})))
        return dict(output=str(output))


class FakeMasks:
    score = .9

    def __init__(self, backend, options, *, max_frames, source_root):
        self.backend, self.folder = backend, source_root
        self.events = FakeMasks.events
        self.tracker = SimpleNamespace(close=lambda: self.events.append(('close_sam',)))

    def preview(self, video, reference, **kwargs):
        from video_annotation.mask_tracking.backends import validate_prompt
        validate_prompt(reference['prompt'], (48, 64), self.backend)
        self.events.append(('preview', video.name))
        key = reference['prompt']['object_id']
        mask = np.zeros((48, 64), bool); mask[10:30, 10:35] = True
        return SimpleNamespace(masks={key: mask}, scores={key: self.score})

    def process(self, video, reference, *, roi_id, **kwargs):
        from video_annotation.mask_tracking.backends import validate_prompt
        from video_annotation.mask_tracking.workflow import native_prompt
        validate_prompt(native_prompt(reference, self.backend, 'infer'), (48, 64), self.backend)
        self.events.append((self.backend, video.name, roi_id))
        folder = self.folder/'models'/video.name/self.backend/roi_id
        if self.backend == 'sam21':
            from video_annotation.common.saved_masks import export_saved_tracks
            folder.mkdir(parents=True, exist_ok=True)
            frames = list(range(reference['frame'], 5))
            for frame in frames:
                mask = np.zeros((48, 64), bool); mask[10:30, 10:35] = frame != 3
                np.savez_compressed(folder/f'{frame:06d}.npz', frame_index=frame, roi_id=roi_id, mask=mask)
            write_json(folder/'metadata.json', dict(roi_id=roi_id, frames=frames, reference_frame=reference['frame'],
                backend='sam21', native_format='sam2', object_ids=[reference['prompt']['object_id']]))
            export_saved_tracks(folder, format='sam2', fps=30., image_size=(64, 48))
            return dict(output=str(folder))
        (folder/'geometry').mkdir(parents=True, exist_ok=True)
        frames = list(range(reference['frame'], 5))
        for frame in frames:
            mask = np.zeros((48, 64), bool); mask[10:30, 10:35] = frame != 3
            np.savez_compressed(folder/f'{frame:06d}.npz', frame_index=frame,
                out_obj_ids=np.array([reference['prompt']['object_id']]), out_binary_masks=mask[None])
        write_json(folder/'metadata.json', dict(roi_id=roi_id, frames=frames, reference_frame=reference['frame'],
            backend='sam31', native_format='sam3', object_ids=[reference['prompt']['object_id']]))
        path = folder/'geometry'/f"track_{roi_id if self.backend == 'sam21' else reference['prompt']['object_id']}.csv"
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, ['frame', 'center_x', 'center_y', 'valid',
                                            'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'])
            writer.writeheader()
            for frame in range(reference['frame'], 5):
                writer.writerow(dict(frame=frame, center_x=22+frame, center_y=19., valid=int(frame != 3),
                                     bbox_x=12+frame, bbox_y=10, bbox_w=20, bbox_h=18))
        return dict(output=str(folder))


class CategoryTrackingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.source = dict(width=64, height=48, number_of_frames=5, fps=30., display_rotation_degrees=0)
        self.events = []
        FakeMasks.events = self.events
        self.processor = FakePoints(self.folder, self.events)
        self.router = CategoryProcessor(self.processor, mask_processor_factory=FakeMasks)
        self.video = self.folder/'clip.mp4'; self.video.touch()
        self.other = self.folder/'other.mp4'; self.other.touch()
        key = video_key(self.video).parent
        for master in ('data/reference/rgb', 'data/pseudo-ground-truths/point_tracks',
                       'outputs/videos/point_tracks', 'outputs/runs/point_tracks', 'outputs/history/rgb_points',
                       'outputs/history/rgb_masks'):
            self.addCleanup(shutil.rmtree, ROOT/master/key, True)
        for module in ('video_annotation.rgb_tracking.category_tracking',
                       'video_annotation.rgb_tracking.annotations', 'video_annotation.mask_tracking.annotations'):
            mock = patch(module+'.probe_video', return_value=(self.source, {}))
            mock.start(); self.addCleanup(mock.stop)

    def reference(self, supplied_mask=False):
        mask = np.zeros((48, 64), bool); mask[10:30, 10:35] = True
        return dict(frame=0, point_frames=[0, 1, 2, 0], point_ids=[3, 7, 12, 14],
            points_xy=[[18., 20.], [22., 20.], [24., 20.], [40., 30.]],
            patches=[{'radius': 12}, {'radius': 10},
                     {'radius': 13, **({'mask': mask} if supplied_mask else {})}, {'radius': 10}],
            point_labels=[dict(category=category, properties=['shadow'] if category == 'planar' else [])
                          for category in ('planar', 'physical', 'object_center', 'unassigned')],
            width=64, height=48, coordinate_space=DISPLAY_COORDINATE_SPACE,
            display_rotation_degrees=0, _reference_path=str(self.folder/'reference.csv'))

    def test_options_validate_without_model_imports(self):
        self.assertEqual(normalize_options()['min_sam_score'], .85)
        for value in ({'unknown': True}, {'min_sam_score': float('nan')}, {'categories': []}, {'enabled': 1}):
            with self.assertRaises(ValueError):
                normalize_options(value)
        settings = normalize_options(dict(klt_options={'patch_radius': 14}, sam_options={'objects_per_pass': 1}))
        self.assertEqual(normalize_options(settings), settings)

    def test_dispatch_preserves_queries_pose_raw_centers_and_mask_centers(self):
        from tests._fixtures import make_video
        make_video(self.video, count=5)
        ordinary = self.processor.paths_for(self.video)['tracks']
        ordinary.parent.mkdir(parents=True)
        ordinary.write_text('existing ordinary prediction\n')
        result = self.router.process(self.video, self.reference())
        self.assertEqual(ordinary.read_text(), 'existing ordinary prediction\n')
        self.assertEqual(self.processor.paths_for(self.video)['tracks'], ordinary)
        self.assertTrue((self.router.native_paths_for(self.video, 'planar')['tracks']).is_file())
        public = Path(result['output'])
        self.assertEqual(public.name, 'tracks.json')
        path = materialize_tracks(public)
        metadata = json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(metadata['point_ids'], [3, 7, 12])
        self.assertEqual(metadata['query_frames'], [0, 1, 2])
        self.assertEqual(metadata['point_labels'][0]['properties'], ['shadow'])
        self.assertEqual(result['skipped_points'], [{'point_id': 14, 'reason': 'Unassigned category'}])
        self.assertEqual(self.processor.backend, 'klt-template')
        self.assertEqual(self.processor.backend_options['motion_model'], 'adaptive')
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        planar = next(row for row in rows if row['frame'] == '4' and row['point_id'] == '3')
        self.assertEqual(planar['pose_valid'], '1')
        self.assertEqual(float(planar['warp_h02']), 4.)
        self.assertAlmostEqual(float(planar['raw_x']), float(planar['x'])+.1)
        obj = next(row for row in rows if row['frame'] == '4' and row['point_id'] == '12')
        self.assertEqual(float(obj['x']), 26.)
        self.assertEqual(obj['pose_valid'], '')
        self.assertEqual([float(obj[field]) for field in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h')],
                         [16., 10., 20., 18.])
        gap = next(row for row in rows if row['frame'] == '3' and row['point_id'] == '12')
        self.assertTrue(all(gap[field] == '' for field in ('bbox_x', 'bbox_y', 'bbox_w', 'bbox_h')))
        self.assertTrue(list(point_groups(path, metadata['point_ids'], metadata))[4][1][12][1])
        from video_annotation.rgb_tracking.manual_tracks import TrackEdits
        model = TrackEdits(path)
        self.assertEqual(model.point_ids, [3, 7, 12])
        model.delete_track(7)
        corrected = model.save(path.parent/'corrected/points.csv')
        corrected_metadata = json.loads(corrected.with_suffix('.json').read_text())
        self.assertEqual(corrected_metadata['point_ids'], [3, 12])
        self.assertEqual([label['category'] for label in corrected_metadata['point_labels']],
                         ['planar', 'object_center'])
        from video_annotation.rgb_tracking.track_pose import read_point_pose_tracks
        pose = read_point_pose_tracks(path, video=self.video, source=self.source)
        self.assertTrue(pose['rows_by_frame'][4][3]['pose_valid'])
        self.assertFalse(pose['rows_by_frame'][4][12]['pose_valid'])
        from video_annotation.rgb_tracking.render import render_tracks
        rendered = render_tracks(path, self.router.paths_for(self.video)['overlay'], max_width=64)
        self.assertTrue(rendered['pose_overlay'])
        self.assertEqual(rendered['frames'], 5)

    def test_unknown_confidence_skips_but_supplied_mask_is_trusted(self):
        with patch.object(FakeMasks, 'score', None):
            result = self.router.process(self.video, self.reference())
        self.assertNotIn(12, result['point_ids'])
        self.assertIn('confidence', result['skipped_points'][-1]['reason'])
        self.events.clear()
        with patch.object(FakeMasks, 'score', None):
            result = self.router.process(self.other, self.reference(supplied_mask=True))
        self.assertIn(12, result['point_ids'])
        self.assertFalse(any(event[0] == 'preview' for event in self.events))
        materialized = materialize_tracks(result['output'])
        metadata = json.loads(materialized.with_suffix('.json').read_text())
        mask = materialized.parent/metadata['query_patches'][2]['mask']
        self.assertTrue(mask.is_file())

    def test_sam21_geometry_uses_roi_name_and_constructor_validates_options(self):
        router = CategoryProcessor(self.processor, categories=['object_center'], sam_backend='sam21',
                                   mask_processor_factory=FakeMasks)
        result = router.process(self.video, self.reference(supplied_mask=True))
        self.assertEqual(result['point_ids'], [12])
        self.assertTrue((self.folder/'models'/self.video.name/'sam21/point_12/geometry/track_point_12.csv').is_file())
        for options in (dict(klt_options={'unknown': True}), dict(sam_options={'unknown': True})):
            with self.assertRaises(ValueError):
                CategoryProcessor(self.processor, **options)

    def test_queue_is_grouped_by_category_not_video(self):
        refs = {str(video): self.reference() for video in (self.video, self.other)}
        with patch.object(self.router, '_reference', side_effect=lambda video, ref=None: refs[str(video)]):
            self.router.process_all([self.video, self.other])
        routes = [event[0] for event in self.events if event[0] in ('klt-template', 'tapnextpp', 'sam31')]
        self.assertEqual(routes, ['klt-template', 'klt-template', 'tapnextpp', 'tapnextpp', 'sam31', 'sam31'])
        self.assertEqual(self.events.count(('close_sam',)), 1)

    def test_failure_restores_backend_and_render_does_not_initialize_models(self):
        self.router.categories = ['physical']
        with patch.object(self.processor, 'process', side_effect=RuntimeError('failed')):
            result = self.router.process(self.video, self.reference())
        self.assertEqual(result['complete'], 0)
        self.assertIn('RuntimeError: failed', result['failures'][0]['error'])
        self.assertEqual(self.processor.backend, 'klt-template')
        self.assertFalse(self.router._processing)
        self.router.categories = ['planar']
        result = self.router.process(self.video, self.reference())
        self.events.clear()
        with patch('video_annotation.rgb_tracking.render.render_tracks', return_value={'output': 'overlay.mp4'}) as render:
            self.router.process_all([self.video], mode='render')
        render.assert_called_once()
        self.assertEqual(self.events, [])

    def test_pending_selection_happens_before_any_model_and_trusted_mask_passes(self):
        reference = self.reference()
        reference['point_labels'][0]['properties'] = ['needs_review']
        reference['point_labels'][1]['properties'] = ['mask_required']
        reference['point_labels'][2]['properties'] = ['needs_mask']
        indices, skipped = select_ready_references(reference, self.video)
        self.assertEqual(indices, [])
        self.assertEqual([item['point_id'] for item in skipped], [3, 7, 12, 14])
        with patch.object(self.router, '_sam', side_effect=AssertionError('must not load')):
            result = self.router.process(self.video, reference)
        self.assertEqual(result['complete'], 0)
        self.assertEqual(self.events, [])
        reference = self.reference(supplied_mask=True)
        reference['point_labels'][2]['properties'] = ['mask_required']
        with patch.object(FakeMasks, 'score', None):
            result = self.router.process(self.video, reference)
        self.assertEqual(result['point_ids'], [3, 7, 12])
        self.assertEqual(result['status'], 'complete')
        self.assertFalse(any(event[0] == 'preview' for event in self.events))

    def test_one_invalid_mask_does_not_discard_ready_peers(self):
        reference = self.reference()
        reference['patches'][0]['mask'] = np.zeros((48, 64), bool)
        reference['point_labels'][0]['properties'] = ['mask_required']
        self.router.categories = ['planar', 'physical']
        result = self.router.process(self.video, reference)
        self.assertEqual(result['point_ids'], [7])
        self.assertEqual(result['status'], 'partial')
        pending = next(item for item in result['skipped_points'] if item['point_id'] == 3)
        self.assertIn('invalid initial support', pending['reason'])
        self.assertFalse(any(event[0] == 'klt-template' for event in self.events))
        self.assertEqual(reference['point_ids'], [3, 7, 12, 14])
        self.assertFalse(reference['patches'][0]['mask'].any())

    def test_optional_sam_failure_keeps_finished_klt_and_tap_outputs(self):
        with patch.object(FakeMasks, 'preview', side_effect=ImportError('optional SAM is unavailable')):
            result = self.router.process(self.video, self.reference())
        self.assertEqual(result['point_ids'], [3, 7])
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['failures'][0]['point_ids'], [12])
        self.assertIn('ImportError', result['failures'][0]['error'])
        for category in ('planar', 'physical'):
            self.assertTrue(self.router.native_paths_for(self.video, category)['tracks'].is_file())
        value = json.loads(Path(result['output']).read_text())
        self.assertEqual(value['metadata']['category_tracking']['status'], 'partial')

    def test_bad_reference_and_decode_do_not_abort_the_next_video(self):
        original = self.router._reference
        def references(video, value=None):
            if video == self.video:
                raise ValueError('wrong source identity')
            return original(video, self.reference())
        with patch.object(self.router, '_reference', side_effect=references):
            result = self.router.process_all([self.video, self.other])
        self.assertEqual(result['complete'], 1)
        self.assertEqual(result['results'][0]['video'], str(self.other))
        self.assertEqual(result['failures'][0]['stage'], 'reference')
        self.assertEqual(self.processor.backend, 'klt-template')

    def test_per_object_oom_keeps_the_next_object_and_prior_category(self):
        reference = self.reference()
        reference['point_labels'][1]['category'] = 'object_center'
        original = FakeMasks.process
        def process(model, video, ref, *, roi_id, **kwargs):
            if roi_id == 'point_7':
                raise RuntimeError('CUDA out of memory')
            return original(model, video, ref, roi_id=roi_id, **kwargs)
        with patch.object(FakeMasks, 'process', new=process):
            result = self.router.process(self.video, reference)
        self.assertEqual(result['point_ids'], [3, 12])
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['failures'][0]['point_ids'], [7])
        self.assertIn('out of memory', result['failures'][0]['error'])

    def test_render_failure_retains_predictions_and_continues_queue(self):
        original = self.router._reference
        def references(video, value=None):
            return original(video, self.reference())
        with patch.object(self.router, '_reference', side_effect=references), patch(
                'video_annotation.rgb_tracking.render.render_tracks',
                side_effect=[OSError('decoder failed'), {'output':'second.mp4'}]):
            result = self.router.process_all([self.video, self.other], mode='both')
        self.assertEqual([item['status'] for item in result['results']], ['partial', 'complete'])
        self.assertEqual(result['partial'], 1)
        self.assertEqual(result['complete'], 1)
        self.assertTrue(all(Path(item['output']).is_file() for item in result['results']))

    def test_first_video_renders_before_next_last_category_video_starts(self):
        original = self.router._reference
        def references(video, value=None):
            return original(video, self.reference())
        def render(tracks, output, **kwargs):
            self.events.append(('render', Path(tracks).parent.parent.name))
            return {'output':str(output)}
        with patch.object(self.router, '_reference', side_effect=references), patch(
                'video_annotation.rgb_tracking.render.render_tracks', side_effect=render):
            result = self.router.process_all([self.video, self.other], mode='both')
        self.assertLess(self.events.index(('render', self.video.name)),
                        self.events.index(('sam31', self.other.name, 'point_12')))
        self.assertEqual(self.events.count(('render', self.video.name)), 1)
        self.assertEqual(self.events.count(('render', self.other.name)), 1)
        self.assertEqual(self.events.count(('close_sam',)), 1)
        self.assertEqual([item['video'] for item in result['results']], [str(self.video), str(self.other)])

    def test_physical_only_preference_uses_fixed_klt_options_and_keeps_semantics(self):
        reference = self.reference()
        reference['point_labels'][1]['preferred_tracker'] = 'klt-template'
        self.router.categories = ['physical']
        result = self.router.process(self.video, reference)
        self.assertEqual(result['point_ids'], [7])
        self.assertEqual(self.events[0], ('klt-template', self.video.name, [7]))
        self.assertEqual(self.processor.runs[0]['options'], self.router.klt_options)
        self.assertFalse(any(event[0] in ('tapnextpp', 'sam31') for event in self.events))
        path = materialize_tracks(result['output'])
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(row['category'] == 'physical' and row['backend'] == 'klt-template' for row in rows))
        self.assertTrue(all(row['pose_valid'] == '1' for row in rows))
        metadata = json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(metadata['point_labels'][0]['preferred_tracker'], 'klt-template')

    def test_swapped_point_preferences_wait_for_last_backend_and_keep_ids(self):
        reference = self.reference()
        reference['point_labels'][0]['preferred_tracker'] = 'tapnextpp'
        reference['point_labels'][1]['preferred_tracker'] = 'klt-template'
        self.router.categories = ['planar', 'physical']
        with patch.object(self.router, '_merge', wraps=self.router._merge) as merge:
            result = self.router.process(self.video, reference)
        merge.assert_called_once()
        self.assertEqual([run['backend'] for run in self.processor.runs], ['klt-template', 'tapnextpp'])
        self.assertEqual([run['point_ids'] for run in self.processor.runs], [[7], [3]])
        self.assertEqual(result['point_ids'], [3, 7])
        with materialize_tracks(result['output']).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({(row['point_id'], row['category'], row['backend']) for row in rows},
                         {('3', 'planar', 'tapnextpp'), ('7', 'physical', 'klt-template')})

    def test_mixed_defaults_and_preferences_share_backend_passes_without_duplicates(self):
        reference = self.reference()
        reference['point_labels'][1]['preferred_tracker'] = 'klt-template'
        reference['point_labels'][3] = dict(category='planar', properties=[], preferred_tracker='tapnextpp')
        result = self.router.process(self.video, reference)
        self.assertEqual(result['point_ids'], [3, 7, 12, 14])
        self.assertEqual([(run['backend'], run['point_ids']) for run in self.processor.runs],
                         [('klt-template', [3, 7]), ('tapnextpp', [14])])
        self.assertEqual(self.events.count(('sam31', self.video.name, 'point_12')), 1)
        self.assertEqual(self.events.count(('close_sam',)), 1)
        with materialize_tracks(result['output']).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        keys = [(row['frame'], row['point_id']) for row in rows]
        self.assertEqual(len(set(keys)), len(keys))

    def test_cancellation_and_keyboard_interrupt_are_never_swallowed(self):
        from concurrent.futures import CancelledError
        self.router.categories = ['planar']
        for error in (Cancelled('stop'), CancelledError('stop'), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), patch.object(self.processor, 'process', side_effect=error):
                with self.assertRaises(type(error)):
                    self.router.process(self.video, self.reference())
            self.assertFalse(self.router._processing)
            self.assertEqual(self.processor.backend, 'klt-template')


if __name__ == '__main__':
    unittest.main()
