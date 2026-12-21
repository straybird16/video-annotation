"""Public JSON correction selection, named rendering and data-local releases."""
import csv
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from video_annotation.rgb_tracking import publication
from video_annotation.rgb_tracking.manual_tracks import TrackEdits
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.track_json import export_tracks_json, materialize_tracks
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE


class JsonPublicationTests(unittest.TestCase):
    def setUp(self):
        ROOT.joinpath('data').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.video = self.folder/'clip.mp4'
        self.video.write_bytes(b'synthetic source identity')
        self.mask = self.folder/'reference.png'
        self.mask.write_bytes(b'mask identity; no decoding required')
        self.csv = self.folder/'native/points.csv'
        self.csv.parent.mkdir()
        with self.csv.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['frame', 'point_id', 'x', 'y', 'visible', 'quality_score'])
            writer.writerows([[frame, 4, 20+frame, 24, 1, .99] for frame in range(3)])
        self.csv.with_suffix('.json').write_text(json.dumps(dict(kind='rgb_point_tracks', tracker='klt-template',
            source_video=os.path.relpath(self.video, self.csv.parent), source_size_px=[100, 80],
            source_file_stat=[self.video.stat().st_size, self.video.stat().st_mtime_ns], source_metadata_fps=30.,
            coordinate_space=DISPLAY_COORDINATE_SPACE, display_rotation_degrees=0,
            point_ids=[4], query_frame=0, query_frames=[0], query_points_xy=[[20, 24]], frames=3,
            query_patches=[dict(radius=16, mask=os.path.relpath(self.mask, self.csv.parent))],
            point_labels=[dict(category='planar', properties=[])])))
        self.enterContext(patch('video_annotation.rgb_tracking.track_json._timestamps',
            return_value=(None, dict(timestamp_method='test nominal source FPS', timestamps_inferred=True))))
        self.enterContext(patch('video_annotation.rgb_tracking.manual_tracks.archive_files'))
        self.base = self.folder/'tracks.json'
        export_tracks_json(self.csv, self.base)

    def correction(self):
        model = TrackEdits(materialize_tracks(self.base))
        model.set_anchor(4, 1, 30, 25)
        corrected_csv = model.save(self.folder/'legacy-correction/points.csv')
        corrected = self.folder/'corrected/tracks.json'
        return export_tracks_json(corrected_csv, corrected)

    def test_json_default_names_and_public_save_directory(self):
        saved = []
        model = SimpleNamespace(tracks=self.folder/'.cache/points.csv', public_tracks=self.base,
            save=lambda output, **kwargs: saved.append((output, kwargs)) or output)
        self.assertEqual(publication.save_review(model), self.folder/'corrected/tracks.json')
        self.assertEqual(publication.save_review(model, mode='copy'), self.folder/'manual/tracks.json')
        self.assertEqual(publication.save_review(model, name='review/final.json'), self.folder/'review/final.json')
        self.assertEqual(saved[0][1], dict(tail='keep', join_frame=None))
        for invalid in ('../tracks.json', '/tracks.json', '.cache/tracks.json', 'tracks.txt'):
            with self.assertRaises(ValueError):
                publication._name(invalid)

    def test_preferred_and_named_select_public_json_and_ignore_cache(self):
        corrected = self.correction()
        self.assertEqual(publication.preferred_tracks(self.base), corrected)
        # A canonical JSON and its older CSV correction form one named family.
        legacy = corrected.with_name('points.csv')
        shutil.copy2(self.folder/'legacy-correction/points.csv', legacy)
        shutil.copy2(self.folder/'legacy-correction/points.json', legacy.with_suffix('.json'))
        hidden = self.folder/'.track-cache/one/corrected/tracks.json'
        hidden.parent.mkdir(parents=True)
        shutil.copy2(corrected, hidden)
        self.assertEqual(publication.named_tracks(self.folder), [corrected])
        self.assertEqual(publication.named_tracks(self.folder, 'corrected/tracks.json'), [corrected])
        with patch('video_annotation.rgb_tracking.render.render_tracks', return_value={'output': 'fixture'}) as render:
            output = ROOT/'outputs/videos/json-publication-smoke'
            result = publication.render_named_tracks(self.folder, destination=output)
        self.assertEqual(result['tracks'], 1)
        self.assertEqual(render.call_args.args, (corrected, output/'corrected/tracks.mp4'))

    def test_ready_json_release_rebases_final_destination_and_keeps_provenance(self):
        corrected = self.correction()
        destination = self.folder.with_name(self.folder.name+'-ready')
        self.addCleanup(shutil.rmtree, destination, True)
        original = corrected.read_bytes()
        result = publication.export_ready_tracks(self.folder, 'corrected/points.csv', destination)
        released = destination/'corrected/tracks.json'
        self.assertEqual(result['tracks'], 1)
        collection = json.loads(released.read_text())
        metadata = collection['metadata']
        self.assertEqual((released.parent/metadata['source_video']).resolve(), self.video)
        self.assertEqual((released.parent/metadata['manual_edits']['base_tracks']).resolve(), self.base)
        mask = collection['tracks'][0]['reference']['patch']['mask']
        self.assertEqual((released.parent/mask).resolve(), self.mask)
        self.assertNotIn('.partial-', released.read_text())
        self.assertNotIn('json_source', metadata)
        self.assertEqual(corrected.read_bytes(), original)
        restored = TrackEdits(materialize_tracks(released))
        self.assertEqual(restored.anchors[4][1], (30., 25., True))


if __name__ == '__main__':
    unittest.main()
