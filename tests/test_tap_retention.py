"""Tiny native-prediction lifetime checks; no models, GPU or video decoding."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.rgb_tracking.category_tracking import CategoryProcessor
from video_annotation.rgb_tracking.cleanup_tracks import cleanup_saved_tracks
from video_annotation.rgb_tracking.lifecycle import TrackLifecycle, resolve_point_modes, storage_end_frames
from video_annotation.rgb_tracking.manual_tracks import TrackEdits
from video_annotation.rgb_tracking.reindex import _metadata_ids
from video_annotation.rgb_tracking.render import point_groups, render_tracks
from video_annotation.rgb_tracking.tapnextpp import ROOT, write_json
from video_annotation.rgb_tracking.track_json import materialize_tracks
from video_annotation.rgb_tracking.track_pose import read_point_pose_tracks, write_point_pose_tracks
from video_annotation.rgb_tracking.workflow import export_tracks


class ReappearingTap:
    name, resolution, precision, smoothing_seconds = 'tapnextpp', 512, 'none', 0

    def reset(self):
        self.index = 0

    def infer(self, frames, points=None):
        if points is not None:
            self.points = np.asarray(points, float)
        frame = np.arange(self.index, self.index+len(frames))
        xy = np.repeat(self.points[None], len(frame), axis=0)
        xy[:, :, 0] += frame[:, None]*.25
        xy[frame == 14, :, 0] = -3  # Native visible but outside the image.
        logits = np.where((frame < 2) | ((frame >= 12) & (frame <= 14)), .75, -2.5)
        self.index += len(frame)
        return xy, np.repeat(logits[:, None], len(self.points), axis=1), dict(
            preprocessing_seconds=0., inference_seconds=0., transfer_seconds=0.)

    def provenance(self): return {'fixture': True}
    def environment(self): return {'fixture': True}


class TapRetentionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=ROOT/'data')
        output = tempfile.TemporaryDirectory(dir=ROOT/'outputs')
        self.addCleanup(folder.cleanup); self.addCleanup(output.cleanup)
        self.folder, self.output = Path(folder.name), Path(output.name)
        self.video = self.folder/'source.mp4'; self.video.write_bytes(b'fixture')
        self.source = dict(width=96, height=80, fps=10., number_of_frames=18, display_rotation_degrees=0)
        self.image = np.zeros((80, 96, 3), np.uint8)

    def export(self, starts=None):
        path = self.folder/('grouped.csv' if starts else 'points.csv')
        points = [[20, 30]] if starts is None else [[20, 30], [40, 30]]
        def frames(video, start=0, limit=None, **_):
            return iter([self.image] * min(18-start, limit or 18))
        with patch('video_annotation.rgb_tracking.workflow.video_frames', side_effect=frames), \
             patch('video_annotation.rgb_tracking.workflow.archive_files'):
            export_tracks(self.video, points, 0, path, ReappearingTap(), batch_size=3,
                source=self.source, point_ids=[9] if starts is None else [9, 12], point_frames=starts,
                reacquire_seconds=.1, patch_regions=([8]*len(points), [None]*len(points)))
        return path

    def rows(self, path):
        with path.open(newline='') as source:
            return list(csv.DictReader(source))

    def test_tap_keeps_reappearance_native_logits_raw_centers_and_invisible_tail(self):
        path = self.export()
        rows = self.rows(path)
        policy = json.loads(path.with_suffix('.json').read_text())['track_policy']
        self.assertEqual(len(rows), 18)
        self.assertEqual(policy['point_modes'], {'9':'retain_native'})
        self.assertEqual(policy['point_end_frames'], {'9':13})
        self.assertEqual(storage_end_frames(policy), {'9':17})
        self.assertEqual(rows[12]['visible'], '1')
        self.assertEqual(rows[14]['native_visible'], '1')
        self.assertEqual(rows[14]['visible'], '0')
        self.assertEqual(float(rows[14]['visibility_logit']), .75)
        self.assertEqual(float(rows[14]['raw_x']), -3)
        self.assertEqual(float(rows[17]['visibility_logit']), -2.5)
        self.assertEqual(rows[17]['x'], rows[17]['raw_x'])
        groups = list(point_groups(path, [9], json.loads(path.with_suffix('.json').read_text())))
        self.assertTrue(groups[12][1][9][1])
        self.assertFalse(groups[17][1][9][1])

    def test_mixed_start_grouping_keeps_storage_bounds_per_id(self):
        path = self.export(starts=[0, 6])
        meta = json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(meta['track_policy']['point_modes'], {'9':'retain_native','12':'retain_native'})
        self.assertEqual(storage_end_frames(meta['track_policy']), {'9':17,'12':17})
        rows = self.rows(path)
        self.assertEqual([int(row['frame']) for row in rows if row['point_id']=='12'], list(range(6,18)))
        self.assertEqual(len(list(point_groups(path, [9, 12], meta))), 18)

    def test_renderer_and_pose_read_write_preserve_reappearance_and_native_fields(self):
        path = self.export()
        visible = []
        class Writer:
            def __init__(self, target, *args, **kwargs): Path(target).write_bytes(b'fake MP4')
            def write(self, image): pass
            def close(self): pass
        def draw(image, points, frame, *args, **kwargs):
            visible.append(points[9][1])
            return image
        with patch('video_annotation.rgb_tracking.render.probe_video', return_value=(self.source, {})), \
             patch('video_annotation.rgb_tracking.render.video_frames', return_value=iter([self.image]*18)), \
             patch('video_annotation.rgb_tracking.render.H264Writer', Writer), \
             patch('video_annotation.rgb_tracking.render.archive_files'), \
             patch('video_annotation.rgb_tracking.render.draw_points', side_effect=draw):
            render_tracks(path, self.output/'points.mp4', reacquire_seconds=0, render_options={'show_pose':False})
        self.assertTrue(visible[12])
        self.assertFalse(visible[17])
        with patch('video_annotation.rgb_tracking.track_pose.probe_video', return_value=(self.source, {})):
            data = read_point_pose_tracks(path)
        self.assertEqual(data['rows_by_frame'][12][9]['visible'], 1)
        for values in data['rows_by_frame'].values():
            values[9].update(bbox_x=11, bbox_y=12, bbox_w=8, bbox_h=9, geometry_type='object',
                             qa_unsmoothed_x=25, qa_unsmoothed_y=30, manual_origin='original',
                             homography_interpolated=0)
        target = write_point_pose_tracks(self.folder/'refined.csv', data)
        rows = self.rows(target)
        self.assertEqual(len(rows), 18)
        self.assertEqual(float(rows[14]['visibility_logit']), .75)
        self.assertEqual(float(rows[14]['raw_x']), -3)
        self.assertEqual(rows[14]['native_visible'], '1')
        self.assertEqual(rows[14]['geometry_type'], 'object')
        self.assertEqual(float(rows[14]['bbox_w']), 8)
        self.assertEqual(float(rows[14]['qa_unsmoothed_x']), 25)

    def test_categorized_json_mixes_bounded_planar_and_retained_tap(self):
        tap = self.export()
        planar = self.folder/'planar.csv'
        planar.write_text('frame,point_id,x,y,visible,quality_score\n0,4,20,30,1,1\n1,4,20,30,1,1\n')
        write_json(planar.with_suffix('.json'), dict(point_ids=[4], query_frame=0, query_frames=[0],
            track_policy=dict(point_end_frames={'4':1}, point_modes={'4':'bounded'})))
        point = SimpleNamespace(backend='klt-template', backend_options={'patch_radius':8}, source_root=self.folder,
                                reacquire_seconds=.1, max_frames=None)
        router = CategoryProcessor(point)
        router.paths_for = lambda video: dict(tracks=self.folder/'categorized/tracks.json')
        reference = dict(point_ids=[4,9], point_frames=[0,0], frame=0, width=96, height=80,
            points_xy=[[20,30],[20,30]], patches=[dict(radius=8),dict(radius=8)],
            point_labels=[dict(category='planar',properties=[]),dict(category='physical',properties=[])],
            _reference_path=str(self.folder/'reference.json'))
        job = dict(video=self.video, reference=reference, exports=[('planar',planar),('physical',tap)],
                   masks=[], skipped=[], failures=[])
        with patch('video_annotation.rgb_tracking.category_tracking.probe_video', return_value=(self.source, {})), \
             patch('video_annotation.rgb_tracking.track_json.probe_video', return_value=(self.source, np.arange(19)*1e5)), \
             patch('video_annotation.rgb_tracking.category_tracking.archive_files'):
            output = Path(router._merge(job, cancel=None)['output'])
        csv_path = materialize_tracks(output)
        meta = json.loads(csv_path.with_suffix('.json').read_text())
        self.assertEqual(resolve_point_modes(meta), {'4':'bounded','9':'retain_native'})
        self.assertEqual(storage_end_frames(meta['track_policy']), {'4':1,'9':17})
        rows = [row for row in self.rows(csv_path) if row['point_id']=='9']
        self.assertEqual(len(rows), 18)
        self.assertEqual(float(rows[14]['visibility_logit']), .75)
        self.assertLess(float(rows[14]['quality_score']), 0)
        self.assertEqual(rows[12]['visible'], '1')

    def test_cleanup_and_manual_end_keep_raw_samples_but_respect_exclusive_stop(self):
        path = self.export()
        cleanup_saved_tracks([path], reacquire_seconds=0)
        self.assertEqual(len(self.rows(path)), 18)
        model = TrackEdits(path)
        self.assertTrue(model.preview()[1][12,0])
        model.set_anchor(9, 14, 23.5, 30, visible=False)
        with patch('video_annotation.rgb_tracking.manual_tracks.archive_files'):
            corrected = model.save(self.folder/'corrected/points.csv', tail='stop')
        self.assertEqual(max(int(row['frame']) for row in self.rows(corrected)), 13)
        self.assertEqual(float(self.rows(corrected)[12]['visibility_logit']), .75)
        cleanup_saved_tracks([corrected], reacquire_seconds=0)
        self.assertEqual(max(int(row['frame']) for row in self.rows(corrected)), 13)
        self.assertTrue(TrackEdits(corrected).preview('stop')[1][12,0])

    def test_unknown_legacy_stays_bounded_and_reindex_preserves_resolved_policy(self):
        self.assertEqual(resolve_point_modes({'tracker':'manual','point_ids':[4]}), {'4':'bounded'})
        gate = TrackLifecycle([4,9], 10, .1, point_modes={'4':'bounded','9':'retain_native'})
        values = [gate.step(i,[good,good]).tolist() for i,good in enumerate([True,False,False,False,True])]
        self.assertEqual(values[-1], [False,True])
        value = _metadata_ids(dict(point_ids=[4,9],track_policy=gate.metadata()),{4:0,9:1})
        self.assertEqual(resolve_point_modes(value), {'0':'bounded','1':'retain_native'})
        self.assertEqual(storage_end_frames(value['track_policy']), {'0':0,'1':4})

    def test_cleanup_does_not_invent_discarded_legacy_tap_samples(self):
        path = self.export()
        rows = self.rows(path)[:2]
        with path.open('w',newline='') as output:
            writer=csv.DictWriter(output,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        metadata=json.loads(path.with_suffix('.json').read_text())
        metadata['track_policy']=dict(version=1,reacquire_seconds=.1,source_fps=10.,
            trimmed_terminal_rows=True,point_end_frames={'9':1})
        write_json(path.with_suffix('.json'),metadata)
        cleanup_saved_tracks([path],reacquire_seconds=0)
        metadata=json.loads(path.with_suffix('.json').read_text())
        self.assertEqual(storage_end_frames(metadata['track_policy']),{'9':1})
        self.assertEqual(len(self.rows(path)),2)
        self.assertEqual(len(list(point_groups(path,[9],metadata))),18)


if __name__ == '__main__': unittest.main()
