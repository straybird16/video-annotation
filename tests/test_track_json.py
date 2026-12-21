"""Public track JSON, timestamp, mask and manual-provenance smoke checks."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_annotation.rgb_tracking.tapnextpp import ROOT, write_json
from video_annotation.rgb_tracking.track_json import (KIND, export_tracks_json, is_track_json,
    load_tracks_json, materialize_tracks)
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE
from video_annotation.rgb_tracking.workflow import file_digest


class TrackJsonTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.video = self.folder/'clip.mp4'; self.video.touch()
        self.csv = self.folder/'native/points.csv'
        self.csv.parent.mkdir()
        self.output = self.folder/'public/tracks.json'
        self.mask = self.folder/'mask.png'
        cv2.imwrite(str(self.mask), np.full((48, 64), 255, np.uint8))
        self.rows = [dict(frame=frame, point_id=3, x=20.+frame, y=22., visible=1,
                         quality_score=.97, warp_h00=1., warp_h02=float(frame), reason='',
                         category='planar', backend='klt-template') for frame in range(4)]
        self.metadata = dict(kind='rgb_point_tracks', schema_version=1, tracker='klt-template',
            source_video=os.path.relpath(self.video, self.csv.parent), tracks='points.csv',
            source_size_px=[64, 48], source_file_stat=[0, self.video.stat().st_mtime_ns], source_metadata_fps=30.,
            coordinate_space=DISPLAY_COORDINATE_SPACE, display_rotation_degrees=0,
            query_frame=0, query_frames=[0], frames=4, point_ids=[3], query_points_xy=[[20., 22.]],
            query_patches=[dict(radius=12, mask=os.path.relpath(self.mask, self.csv.parent))],
            point_labels=[dict(category='planar', properties=['partial_occlusion'])],
            track_policy=dict(version=1, source_fps=30., reacquire_seconds=.5, trimmed_terminal_rows=True,
                              point_end_frames={'3':3}, point_start_frames={'3':0}))
        self.write_csv()

    def write_csv(self):
        with self.csv.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, list(self.rows[0]))
            writer.writeheader(); writer.writerows(self.rows)
        self.metadata.update(tracks_sha256=file_digest(self.csv), tracks_bytes=self.csv.stat().st_size)
        write_json(self.csv.with_suffix('.json'), self.metadata)

    def timestamps(self):
        return patch('video_annotation.rgb_tracking.track_json.probe_video',
                     return_value=({}, np.array([0., 33000., 68000., 110000., 150000.])))

    def test_typed_samples_pts_and_roundtrip_paths(self):
        with self.timestamps():
            export_tracks_json(self.csv, self.output)
        self.assertFalse(is_track_json(self.csv.with_suffix('.json')))
        self.assertTrue(is_track_json(self.output))
        value = load_tracks_json(self.output)
        self.assertNotIn('point_ids', value['metadata'])
        track = value['tracks'][0]
        self.assertEqual(track['point_id'], 3)
        self.assertNotIn('point_id', track['columns'])
        self.assertNotIn('backend', track['columns'])
        self.assertEqual(track['properties'], ['partial_occlusion'])
        self.assertEqual(track['samples'][2][track['columns'].index('timestamp_us')], 68000.)
        self.assertIsNone(track['samples'][0][track['columns'].index('reason')])
        cache = materialize_tracks(self.output)
        self.assertEqual(cache, materialize_tracks(self.output))
        metadata = json.loads(cache.with_suffix('.json').read_text())
        self.assertEqual((cache.parent/metadata['source_video']).resolve(), self.video)
        self.assertEqual((cache.parent/metadata['query_patches'][0]['mask']).resolve(), self.mask)
        self.assertEqual(metadata['json_source']['sha256'], file_digest(self.output))
        with cache.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(float(rows[3]['warp_h02']), 3.)
        with self.timestamps():
            copy = export_tracks_json(cache, self.folder/'copy/tracks.json')
        copied = load_tracks_json(copy)
        self.assertNotIn('json_source', copied['metadata'])
        self.assertEqual(copied['tracks'][0]['samples'], track['samples'])

    def test_preferred_tracker_survives_public_json_and_compatibility_roundtrip(self):
        self.metadata['point_labels'][0].update(category='physical', preferred_tracker='klt-template')
        for row in self.rows:
            row['category'] = 'physical'
        self.write_csv()
        with self.timestamps():
            export_tracks_json(self.csv, self.output)
        track = load_tracks_json(self.output)['tracks'][0]
        self.assertEqual((track['category'], track['preferred_tracker'], track['backend']),
                         ('physical', 'klt-template', 'klt-template'))
        cache = materialize_tracks(self.output)
        metadata = json.loads(cache.with_suffix('.json').read_text())
        self.assertEqual(metadata['point_labels'][0]['preferred_tracker'], 'klt-template')
        with self.timestamps():
            copy = export_tracks_json(cache, self.folder/'copy/tracks.json')
        self.assertEqual(load_tracks_json(copy)['tracks'][0]['preferred_tracker'], 'klt-template')

    def test_nominal_fallback_is_explicit_and_nonfinite_is_rejected(self):
        with patch('video_annotation.rgb_tracking.track_json.probe_video', side_effect=ValueError('No PTS')):
            export_tracks_json(self.csv, self.output)
        value = load_tracks_json(self.output)
        self.assertTrue(value['metadata']['timestamps_inferred'])
        self.assertIn('No PTS', value['metadata']['timestamp_warning'])
        value['tracks'][0]['samples'][0][value['tracks'][0]['columns'].index('x')] = float('nan')
        self.output.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            materialize_tracks(self.output)

    def test_manual_json_does_not_overwrite_csv_sidecar_and_can_save_twice(self):
        from video_annotation.rgb_tracking.manual_tracks import TrackEdits
        model = TrackEdits(self.csv)
        before = self.csv.with_suffix('.json').read_bytes()
        with self.assertRaises(ValueError):
            model.save(self.csv.with_suffix('.json'))
        self.assertEqual(self.csv.with_suffix('.json').read_bytes(), before)
        target = self.folder/'corrected/tracks.json'
        with self.timestamps(), patch('video_annotation.rgb_tracking.manual_tracks.archive_files'):
            model.set_anchor(3, 1, 22., 22.)
            model.save(target)
            model.set_anchor(3, 2, 23., 22.)
            self.assertEqual(model.save(), target)
        self.assertEqual(TrackEdits(target).public_tracks, self.csv)

    def test_mask_npz_pointer_and_reexport_preserve_frame_object_identity(self):
        native = self.folder/'sam31/track'; native.mkdir(parents=True)
        write_json(native/'metadata.json', dict(native_format='sam3', object_ids=[4], frames=list(range(4))))
        mask = np.zeros((48, 64), bool); mask[10:20, 12:22] = True
        for frame in range(4):
            np.savez_compressed(native/f'{frame:06d}.npz', frame_index=frame,
                                out_obj_ids=np.array([4]), out_binary_masks=mask[None])
        self.metadata['point_labels'][0]['category'] = 'object_center'
        for row in self.rows:
            row.update(category='object_center', backend='sam31')
        self.write_csv()
        with self.timestamps():
            export_tracks_json(self.csv, self.output, mask_sources=[dict(point_id=3, masks=str(native))])
        value = load_tracks_json(self.output)
        track = value['tracks'][0]
        pointer = track['samples'][2][track['columns'].index('mask')]
        self.assertEqual(pointer['object_id'], 4)
        self.assertEqual((self.output.parent/pointer['path']).resolve(), native/'000002.npz')
        cache = materialize_tracks(self.output)
        with self.timestamps():
            copy = export_tracks_json(cache, self.folder/'corrected/tracks.json')
        pointer2 = load_tracks_json(copy)['tracks'][0]['samples'][2][-1]
        self.assertEqual((copy.parent/pointer2['path']).resolve(), native/'000002.npz')

    def test_manual_json_provenance_points_to_public_source_and_validates(self):
        with self.timestamps():
            export_tracks_json(self.csv, self.output)
        base_cache = materialize_tracks(self.output)
        correction = self.folder/'correction_csv/points.csv'; correction.parent.mkdir()
        correction.write_bytes(base_cache.read_bytes())
        metadata = json.loads(base_cache.with_suffix('.json').read_text())
        # A real manual save rebases these paths and records immutable base hashes.
        metadata['source_video'] = os.path.relpath(self.video, correction.parent)
        metadata['query_patches'][0]['mask'] = os.path.relpath(self.mask, correction.parent)
        metadata['manual_edits'] = dict(base_tracks=os.path.relpath(base_cache, correction.parent),
            base_tracks_sha256=file_digest(base_cache), base_metadata_sha256=file_digest(base_cache.with_suffix('.json')),
            anchors={}, tail='keep', join_frame=None)
        write_json(correction.with_suffix('.json'), metadata)
        corrected = self.folder/'corrected/tracks.json'
        with self.timestamps():
            export_tracks_json(correction, corrected)
        value = load_tracks_json(corrected)
        manual = value['metadata']['manual_edits']
        self.assertEqual(manual['base_format'], KIND)
        self.assertEqual((corrected.parent/manual['base_tracks']).resolve(), self.output)
        self.assertNotIn('.track-json', manual['base_tracks'])
        fixed = materialize_tracks(corrected)
        result = json.loads(fixed.with_suffix('.json').read_text())['manual_edits']
        self.assertEqual((fixed.parent/result['base_tracks']).resolve(), base_cache)
        self.assertEqual(result['base_tracks_sha256'], file_digest(base_cache))
        self.output.write_text(self.output.read_text()+'\n')
        with self.assertRaisesRegex(ValueError, 'Original JSON tracks changed'):
            materialize_tracks(corrected)

    def test_publication_destination_rebases_against_final_not_staging(self):
        stage = self.folder/'staged/tracks.json'
        destination = self.folder/'released/sub/tracks.json'
        with self.timestamps():
            export_tracks_json(self.csv, stage, destination=destination)
        value = json.loads(stage.read_text())
        self.assertEqual((destination.parent/value['metadata']['source_video']).resolve(), self.video)
        self.assertEqual((destination.parent/value['tracks'][0]['reference']['patch']['mask']).resolve(), self.mask)

    def test_real_manual_model_saves_and_reopens_public_json(self):
        from video_annotation.rgb_tracking.manual_tracks import TrackEdits
        with self.timestamps():
            export_tracks_json(self.csv, self.output)
        model = TrackEdits(self.output)
        model.set_anchor(3, 2, 23.25, 22.)
        corrected = self.folder/'reviewed/tracks.json'
        with self.timestamps():
            self.assertEqual(model.save(corrected), corrected)
        reopened = TrackEdits(corrected)
        self.assertEqual(reopened.public_tracks, self.output)
        self.assertAlmostEqual(reopened.preview()[0][2, 0, 0], 23.25)
        value = load_tracks_json(corrected)
        self.assertEqual(value['metadata']['manual_edits']['base_format'], KIND)
        self.assertNotIn('.track-json', json.dumps(value))


if __name__ == '__main__':
    unittest.main()
