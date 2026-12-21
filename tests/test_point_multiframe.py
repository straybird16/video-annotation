"""Small mixed-start reference and native KLT export checks, without models/UI."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_annotation.common.source_paths import video_key
from video_annotation.rgb_tracking.annotations import PointController, read_reference, save_reference
from video_annotation.rgb_tracking.backends import make_tracker
from video_annotation.rgb_tracking.lifecycle import TrackLifecycle
from video_annotation.rgb_tracking.render import point_groups
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.workflow import export_tracks


class MultiFrameReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        # References no longer live below the source folder or selected queue root.
        references = ROOT/'data/reference/rgb'/video_key(self.folder/'clip.mp4').parent
        self.addCleanup(shutil.rmtree, references, True)
        self.video = self.folder/'clip.mp4'
        self.video.touch()
        self.source = dict(width=96, height=80, number_of_frames=8, fps=30., display_rotation_degrees=0)
        self.image = np.zeros((80, 96, 3), np.uint8)

    def test_save_reload_and_frame_switch_preserve_all_labels(self):
        with patch('video_annotation.rgb_tracking.annotations.probe_video', return_value=(self.source, {})):
            controller = PointController([self.video], source_root=self.folder,
                                         reader=lambda *_: self.image.copy())
            controller.add([24, 28])
            controller.load_frame(4)
            controller.add([60, 40])
            controller.set_patch(0, radius=18, mask=np.ones((80, 96), bool))
            self.assertEqual(controller.point_ids, [1])
            self.assertEqual(controller.reference_frames, [0, 4])
            controller.load_frame(0)
            self.assertEqual(controller.points, [[24, 28]])
            saved = controller.save()
            self.assertEqual(saved['point_frames'], [0, 4])
            loaded = read_reference(self.video, 96, 80, source=self.source, source_root=self.folder)
            self.assertEqual(loaded['point_frames'], [0, 4])
            self.assertEqual(loaded['point_ids'], [0, 1])
            controller.load_frame(4)
            self.assertTrue(controller.patches[0]['mask'].any())
            controller.add([70, 50]); controller.undo(); controller.add([72, 50])
            self.assertEqual(controller.point_ids, [1, 2])
            controller.remove(0)
            self.assertEqual(controller.point_ids, [1])
            self.assertEqual(controller.all_reference()['point_ids'], [0, 1])
            controller.save()
            restarted = PointController([self.video], source_root=self.folder, reader=lambda *_: self.image.copy())
            self.assertEqual(restarted.reference_frames, [0, 4])
            restarted.load_frame(4)
            self.assertEqual(restarted.points, [[72, 50]])
            legacy = save_reference(self.video, 2, [[32, 32]], 96, 80, source_root=self.folder)
            self.assertEqual(legacy['point_frames'], [2])

    def test_drawn_box_and_hidden_types_survive_reopen_and_edit(self):
        from video_annotation.rgb_tracking.ostrack import collect_queries
        with patch('video_annotation.rgb_tracking.annotations.probe_video', return_value=(self.source, {})), \
             patch('video_annotation.rgb_tracking.ostrack.probe_video', return_value=(self.source, {})):
            controller = PointController([self.video], reader=lambda *_: self.image)
            controller.add([25, 25], label={'category': 'planar'})
            controller.add([32, 20], label={'category': 'physical'})
            controller.load_frame(4)
            self.assertFalse(controller.add_box([20, 12], [20, 12]))
            self.assertTrue(controller.add_box([60, 52], [30, 12]))
            self.assertEqual(controller.starts_by_type(), {'planar': [0], 'physical': [0], 'object_center': [4]})
            controller.save()
            controller.load(0)
            controller.remove(0)
            saved = controller.save()
            self.assertEqual(saved['point_ids'], [1, 2])
            _, queries, _ = collect_queries(self.video, include_sam=False)
            self.assertEqual(len(queries), 1)
            self.assertEqual((queries[0]['point_id'], queries[0]['frame']), (2, 4))
            self.assertEqual(queries[0]['bbox_xywh'], [30, 12, 30, 40])
            self.assertEqual(queries[0]['patch']['radius'], 25)
            self.assertNotIn('mask', queries[0]['patch'])

    def test_saved_sparse_ids_survive_gui_reload_edits_and_undo(self):
        mask = np.zeros((80, 96), bool)
        mask[34:47, 54:67] = True
        with patch('video_annotation.rgb_tracking.annotations.probe_video', return_value=(self.source, {})):
            save_reference(self.video, 0, [[24, 28], [60, 40]], 96, 80,
                           source_root=self.folder, point_ids=[2, 5], point_frames=[0, 4],
                           patches=[{'radius': 12}, {'radius': 18, 'mask': mask}])
            controller = PointController([self.video], source_root=self.folder,
                                         reader=lambda *_: self.image.copy())
            self.assertFalse(controller.dirty)
            self.assertEqual(controller.all_reference()['point_ids'], [2, 5])
            controller.load_frame(4)
            self.assertEqual(controller.point_ids, [5])
            self.assertTrue(controller.patches[0]['mask'].any())
            controller.remove(0)
            self.assertEqual(controller.all_reference()['point_ids'], [2])
            controller.undo()
            self.assertEqual(controller.point_ids, [5])
            controller.add([72, 50])
            self.assertEqual(controller.point_ids, [5, 6])
            controller.undo()
            self.assertEqual(controller.save()['point_ids'], [2, 5])
            restarted = PointController([self.video], source_root=self.folder,
                                        reader=lambda *_: self.image.copy())
            self.assertEqual(restarted.all_reference()['point_ids'], [2, 5])

    def test_native_klt_groups_have_own_queries_masks_and_identity_warps(self):
        base = np.random.default_rng(6).integers(0, 256, (80, 96), dtype=np.uint8)
        frames = [cv2.cvtColor(cv2.warpAffine(base, np.float32([[1, 0, i], [0, 1, 0]]), (96,80)),
                               cv2.COLOR_GRAY2BGR) for i in range(8)]
        tracker = make_tracker('klt-template', {'patch_radius': 12, 'motion_model': 'affine',
                                               'stop_on_occlusion': False})
        output = self.folder/'points.csv'
        masks = [None, np.ones((80, 96), bool)]
        with patch('video_annotation.rgb_tracking.workflow.video_frames',
                   side_effect=lambda video, start=0, limit=None, **_: iter(frames[start:start+limit if limit else None])):
            export_tracks(self.video, [[24, 28], [64, 40]], 0, output, tracker,
                          source=self.source, batch_size=3, point_ids=[0, 1], point_frames=[0, 4],
                          patch_regions=([12, 15], masks), reacquire_seconds=0)
        metadata = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual(metadata['query_frames'], [0, 4])
        self.assertEqual(metadata['frames'], 8)
        self.assertEqual(metadata['temporal_query_groups'], 2)
        self.assertTrue((self.folder/metadata['query_patches'][1]['mask']).is_file())
        with output.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertFalse(any(int(row['frame']) < 4 and row['point_id'] == '1' for row in rows))
        for identity, start in [(0, 0), (1, 4)]:
            row = next(row for row in rows if int(row['frame']) == start and int(row['point_id']) == identity)
            self.assertEqual(row['visible'], '1')
            matrix = np.array([float(row[f'warp_h{i}{j}']) for i in range(3) for j in range(3)]).reshape(3,3)
            np.testing.assert_allclose(matrix, np.eye(3), atol=1e-5)
        groups = list(point_groups(output, [0, 1], metadata))
        self.assertTrue(all(not group[1][1] for _, group in groups[:4]))
        self.assertTrue(groups[4][1][1][1])
        self.assertEqual(metadata['quality_summary']['initial_valid_points'], 2)
        with (self.folder/metadata['quality_file']).open(newline='') as stream:
            quality = list(csv.DictReader(stream))
        self.assertEqual([(row['frame'], row['point_id']) for row in rows],
                         [(row['frame'], row['point_id']) for row in quality])
        from video_annotation.rgb_tracking.cleanup_tracks import cleanup_saved_tracks
        cleanup_saved_tracks([output], reacquire_seconds=0)
        cleaned = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual(cleaned['query_frames'], [0, 4])
        self.assertEqual(cleaned['track_policy']['point_end_frames']['1'], 7)
        self.assertEqual(len(list(point_groups(output, [0, 1], cleaned))), 8)
        from video_annotation.rgb_tracking.manual_tracks import TrackEdits
        from video_annotation.rgb_tracking.track_pose import read_point_pose_tracks, write_point_pose_tracks
        from video_annotation.pose.workflow import refine_point_tracks
        model = TrackEdits(output)
        model.set_anchor(1, 6, 66., 40.)
        correction = model.save(self.folder/'corrected/points.csv')
        corrected = TrackEdits(correction)
        self.assertEqual(corrected.query_frames, [0, 4])
        self.assertTrue(corrected.preview()[1][7, 1])
        data = read_point_pose_tracks(output, source=self.source)
        self.assertEqual(data['supports'][1]['reference_frame'], 4)
        self.assertFalse(data['rows_by_frame'][3][1]['visible'])
        self.assertTrue(data['rows_by_frame'][4][1]['pose_valid'])
        consolidated = write_point_pose_tracks(self.folder/'consolidated/points.csv', data)
        self.assertEqual(json.loads(consolidated.with_suffix('.json').read_text())['query_frames'], [0, 4])
        with patch('video_annotation.pose.workflow.probe_video', return_value=(self.source, {})), \
             patch('video_annotation.pose.workflow.video_frames',
                   side_effect=lambda video, start=0, limit=None, **_: iter(frames[start:start+limit if limit else None])):
            refined = refine_point_tracks(output, output_dir=self.folder/'refined', method='patch_hybrid',
                                          overlay=False, gap_seconds=0, force=True, fill_missing=False)
        refined_path = Path(refined['tracks'])
        refined_metadata = json.loads(refined_path.with_suffix('.json').read_text())
        self.assertEqual(refined_metadata['query_frames'], [0, 4])
        with refined_path.open(newline='') as stream:
            refined_rows = list(csv.DictReader(stream))
        self.assertFalse(any(int(row['frame']) < 4 and row['point_id'] == '1' for row in refined_rows))
        self.assertTrue(any(row['frame'] == '7' and row['point_id'] == '1' and row['visible'] == '1'
                            for row in refined_rows))


    def test_reindex_and_smoothing_preserve_per_point_queries(self):
        from video_annotation.rgb_tracking.reindex import _metadata_ids
        from video_annotation.rgb_tracking.smoothing import smooth_rows
        metadata = dict(point_ids=[3, 7], query_frames=[0, 4], query_frame=0,
                        source_metadata_fps=30., source_size_px=[96, 80],
                        track_policy={'point_start_frames': {'3': 0, '7': 4}})
        remapped = _metadata_ids(metadata, {3: 0, 7: 1})
        self.assertEqual(remapped['track_policy']['point_start_frames'], {'0': 0, '1': 4})
        rows = [dict(frame=frame, point_id=7, x=40+(frame % 2), y=40., visible=1)
                for frame in range(4, 12)]
        first = dict(rows[0])
        smooth_rows(rows, metadata, .2)
        self.assertEqual(rows[0]['x'], first['x'])
        self.assertEqual(rows[0]['center_smoothed'], 0)

    def test_delayed_start_does_not_spend_reacquisition_window(self):
        gate = TrackLifecycle([0, 1], 30, 0, start_frames=[0, 4])
        for frame in range(4):
            np.testing.assert_array_equal(gate.step(frame, [True, False]), [True, False])
        np.testing.assert_array_equal(gate.step(4, [True, True]), [True, True])


if __name__ == '__main__':
    unittest.main()
