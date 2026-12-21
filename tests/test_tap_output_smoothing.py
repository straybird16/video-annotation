"""TAP export/configuration smoke checks; no model, video decode or rendering."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.rgb_tracking.__main__ import parser, resolve_session_args, tracking_configuration
from video_annotation.rgb_tracking.labeler import settings_fields
from video_annotation.rgb_tracking.session import apply_settings, save_settings, settings_snapshot
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.workflow import Processor, export_tracks


class RecordedTap:
    name, resolution, precision = 'tapnextpp', 512, 'none'

    def __init__(self, seconds=.1):
        self.smoothing_seconds = seconds
        self.reset()

    def reset(self):
        self.index = 0

    def provenance(self):
        return {'fixture': True}

    def environment(self):
        return {'fixture': True}

    def infer(self, images, points=None):
        if points is not None:
            self.points = np.asarray(points, float)
        f = np.arange(self.index, self.index + len(images))
        displacement = .2*f + .01*f*f + np.where(f % 2, .6, -.6)
        displacement[f == 0] = 0
        xy = np.repeat(self.points[None], len(images), axis=0)
        xy[:, :, 0] += displacement[:, None]
        valid = ~np.isin(f, [8, 9, 19, 20])
        self.index += len(images)
        return xy, np.repeat(np.where(valid, 1., -1.)[:, None], len(self.points), axis=1), dict(
            preprocessing_seconds=0., inference_seconds=0., transfer_seconds=0.)


class TapSmoothingTests(unittest.TestCase):
    def test_default_gui_field_and_session_cli_override(self):
        processor = Processor()
        self.assertEqual(processor.options['smoothing_seconds'], .1)
        field = settings_fields(processor)['smoothing_seconds']
        self.assertEqual((field['value'], field['target']), (.1, 'tap'))
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as directory:
            processor.set_runtime_options({'smoothing_seconds': .2})
            path = save_settings(Path(directory)/'session.json', settings_snapshot(
                processor, source_dir=ROOT/'data/videos/rgb'))
            restored = Processor()
            apply_settings(restored, json.loads(path.read_text()))
            self.assertEqual(restored.options['smoothing_seconds'], .2)
            argv = ['process', '--config', str(path), '--tap-smoothing-seconds', '0']
            args = parser().parse_args(argv)
            resolve_session_args(args, argv)
            _, options = tracking_configuration(args)
            self.assertEqual(options['smoothing_seconds'], 0)
            argv = ['process', '--config', str(path)]
            args = parser().parse_args(argv)
            resolve_session_args(args, argv)
            self.assertEqual(tracking_configuration(args)[1]['smoothing_seconds'], .2)

    def test_categorized_cli_retains_separate_tap_setting(self):
        args = parser().parse_args(['process', '--source-dir', 'data/videos/rgb',
            '--by-category', '--tap-smoothing-seconds', '0.2', '--output-smoothing-seconds', '0.3'])
        klt, tap = tracking_configuration(args)
        self.assertEqual(klt['output_smoothing_seconds'], .3)
        self.assertEqual(tap['smoothing_seconds'], .2)
        self.assertEqual(Processor(**tap).options['smoothing_seconds'], .2)

    def test_invalid_window_rejected_without_model_loading(self):
        for value in (-1, True, float('nan'), 11):
            with self.assertRaises(ValueError):
                Processor(smoothing_seconds=value)
            with self.assertRaises(ValueError):
                Processor().set_runtime_options({'smoothing_seconds': value})

    def export(self, folder, seconds, *, starts=None):
        video = folder/'video.mp4'; video.touch()
        source = dict(width=96, height=96, fps=30., number_of_frames=21, display_rotation_degrees=0)
        image = np.zeros((96, 96, 3), np.uint8)
        def frames(_video, first=0, limit=None, **_):
            return iter([image] * min(21-first, limit if limit is not None else 21))
        output = folder/f'points_{seconds}_{starts is not None}.csv'
        points = [[24, 40]] if starts is None else [[24, 40], [44, 40]]
        with patch('video_annotation.rgb_tracking.workflow.video_frames', side_effect=frames), \
             patch('video_annotation.rgb_tracking.workflow.archive_files'):
            export_tracks(video, points, 0, output, RecordedTap(seconds), batch_size=3,
                          source=source, point_ids=list(range(len(points))), point_frames=starts)
        with output.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        return rows, json.loads(output.with_suffix('.json').read_text())

    def test_completed_export_is_smoothed_after_lifetime_cleanup(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
            rows, meta = self.export(Path(directory), .1)
            self.assertEqual(meta['trajectory_smoothing']['polynomial_order'], 2)
            self.assertGreater(meta['trajectory_smoothing']['changed_centers'], 0)
            self.assertEqual([int(row['frame']) for row in rows], list(range(21)))
            self.assertEqual(float(rows[0]['x']), 24)
            self.assertEqual(meta['track_policy']['point_end_frames'], {'0':18})
            self.assertEqual(meta['track_policy']['point_storage_end_frames'], {'0':20})
            for frame in (8, 9):
                self.assertEqual(rows[frame]['visible'], '0')
                self.assertEqual(rows[frame]['x'], rows[frame]['raw_x'])
            selected = [r for r in rows if int(r['frame']) in (2, 3, 4, 5)]
            expected = np.array([24 + .2*int(r['frame']) + .01*int(r['frame'])**2 for r in selected])
            self.assertLess(np.std([float(r['x']) for r in selected]-expected),
                            np.std([float(r['raw_x']) for r in selected]-expected))

    def test_disabled_filter_and_multiple_reference_starts(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
            rows, meta = self.export(Path(directory), 0)
            self.assertNotIn('trajectory_smoothing', meta)
            self.assertEqual(rows[0]['raw_x'], rows[0]['x'])
            rows, meta = self.export(Path(directory), .1, starts=[0, 6])
            self.assertEqual(meta['query_frames'], [0, 6])
            for identity, frame, x in ((0, 0, 24), (1, 6, 44)):
                row = next(r for r in rows if int(r['point_id']) == identity and int(r['frame']) == frame)
                self.assertEqual(float(row['x']), x)
            self.assertEqual(meta['trajectory_smoothing']['changed_centers'],
                             sum(int(row['center_smoothed']) for row in rows))
