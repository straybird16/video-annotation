"""Small CPU checks for sparse manual corrections, provenance and safe saves."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.rgb_tracking.manual_tracks import TrackEdits
from video_annotation.rgb_tracking.render import point_groups
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.workflow import file_digest
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE


class ManualPointTrackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="manual-point-smoke-", dir=ROOT/"data")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.video = self.folder/"clip.mp4"
        self.video.write_bytes(b"synthetic source identity; no decoding needed")
        self.tracks = self.folder/"base.csv"
        self.original_rows = []
        with self.tracks.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "point_id", "x", "y", "visible", "visibility_logit"])
            for frame in range(10, 17):
                for identity, start in ((7, 10), (42, 25)):
                    visible = not (identity == 7 and frame == 15)
                    row = [frame, identity, start+frame-10, 20+identity/7, int(visible), 2 if visible else -2]
                    writer.writerow(row)
                    self.original_rows.append(row)
        metadata = {"kind": "rgb_point_tracks", "tracker": "klt-template", "source_video": "clip.mp4",
                    "source_size_px": [100, 80], "source_file_stat": [self.video.stat().st_size, self.video.stat().st_mtime_ns],
                    "source_metadata_fps": 30., "coordinate_space": DISPLAY_COORDINATE_SPACE,
                    "display_rotation_degrees": 0, "point_ids": [7, 42], "query_frame": 10, "frames": 7,
                    "algorithm": {"obsolete_fit": True}, "quality_file": "old.quality.csv", "warp_geometry": {"old": True}}
        self.tracks.with_suffix(".json").write_text(json.dumps(metadata))
        self.archive = patch("video_annotation.rgb_tracking.manual_tracks.archive_files")
        self.history = self.archive.start()
        self.addCleanup(self.archive.stop)

    def test_disjoint_qa_repairs_keep_original_centers_visibility_and_pose(self):
        self.add_pose_columns()
        model = TrackEdits(self.tracks)
        for frame, x, y in ((10, 10, 21), (12, 18, 28), (15, 24, 30), (16, 26, 31)):
            model.set_anchor(7, frame, x, y)
        output = model.save(self.folder/'qa.csv', interpolation_gap_frames=2)
        loaded = TrackEdits(output)
        self.assertEqual(loaded.interpolation_gap_frames, 2)
        self.assertFalse(loaded.dirty)
        xy, visible, labels = loaded.preview()
        np.testing.assert_array_equal(xy[3:5], model.original_xy[3:5])
        np.testing.assert_array_equal(visible[3:5], model.original_visible[3:5])
        self.assertEqual(labels[3:5, 0].tolist(), ['original', 'original'])
        self.assertEqual(labels[1, 0], 'interpolated')
        with self.tracks.open(newline='') as stream:
            original = {(r['frame'], r['point_id']): r for r in csv.DictReader(stream)}
        with output.open(newline='') as stream:
            corrected = {(r['frame'], r['point_id']): r for r in csv.DictReader(stream)}
        for frame in ('13', '14'):
            for key in ('fit_score', 'pose_valid', 'homography_valid',
                        *(f'warp_h{a}{b}' for a in range(3) for b in range(3))):
                self.assertEqual(corrected[frame, '7'][key], original[frame, '7'][key])

    def test_qa_versions_bound_visible_repairs_but_keep_hidden_intervals(self):
        from tests._fixtures import make_video
        make_video(self.video, width=100, height=80, count=17)
        sidecar = self.tracks.with_suffix('.json')
        metadata = json.loads(sidecar.read_text())
        metadata['source_file_stat'] = [self.video.stat().st_size, self.video.stat().st_mtime_ns]
        sidecar.write_text(json.dumps(metadata))
        model = TrackEdits(self.tracks)
        for frame, x in ((10, 10), (11, 20), (16, 30)):
            model.set_anchor(7, frame, x, 25)
        model.set_anchor(42, 11, 26, 26, visible=False)
        model.set_anchor(42, 16, 31, 26, visible=True)
        outputs = model.save_versions(self.folder/'qa', step=8)
        loaded = TrackEdits(outputs['interpolated'])
        self.assertEqual(loaded.interpolation_gap_frames, 4)
        xy, visible, labels = loaded.preview()
        np.testing.assert_array_equal(xy[2:6, 0], model.original_xy[2:6, 0])
        self.assertEqual(labels[2:6, 0].tolist(), ['original']*4)
        self.assertFalse(visible[1:6, 1].any())
        self.assertTrue(visible[6, 1])
        record = json.loads(Path(outputs['edits']).read_text())
        self.assertEqual(record['edits']['interpolation_gap_frames'], 4)

    def test_qa_step32_interpolates_at_most16_frames(self):
        from tests._fixtures import make_video
        make_video(self.video, width=100, height=80, count=50)
        with self.tracks.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['frame', 'point_id', 'x', 'y', 'visible', 'visibility_logit'])
            for frame in range(10, 50):
                for identity in (7, 42):
                    writer.writerow([frame, identity, frame, 25, 1, 2])
        sidecar = self.tracks.with_suffix('.json')
        meta = json.loads(sidecar.read_text())
        meta['frames'] = 40
        meta['source_file_stat'] = [self.video.stat().st_size, self.video.stat().st_mtime_ns]
        sidecar.write_text(json.dumps(meta))
        before = self.tracks.read_bytes()
        model = TrackEdits(self.tracks)
        for frame, x in ((10, 20), (26, 36), (43, 50)):
            model.set_anchor(7, frame, x, 25)
        outputs = model.save_versions(self.folder/'qa', step=32)
        saved = TrackEdits(outputs['interpolated'])
        xy, visible, labels = saved.preview()
        self.assertEqual(saved.interpolation_gap_frames, 16)
        self.assertEqual(labels[8, 0], 'interpolated')
        np.testing.assert_allclose(xy[8, 0], [28, 25])
        self.assertEqual(labels[24, 0], 'original')
        np.testing.assert_allclose(xy[24, 0], [34, 25])
        self.assertTrue(visible.all())
        self.assertEqual(self.tracks.read_bytes(), before)
        record = json.loads(Path(outputs['edits']).read_text())
        self.assertEqual(record['backtrack_step'], 16)
        self.assertEqual(record['edits']['pose_gap_frames'], 16)

    def test_absolute_linear_positions_original_spans_ids_and_undo(self):
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 11.5, 30.)
        model.set_anchor(7, 14, 20.5, 36.)
        xy, visible, labels = model.preview()
        self.assertEqual(model.point_ids, [7, 42])
        np.testing.assert_array_equal(model.frames, np.arange(10, 17))
        np.testing.assert_allclose(xy[1:5, 0], [[11.5, 30], [14.5, 32], [17.5, 34], [20.5, 36]])
        np.testing.assert_array_equal(xy[[0, 5, 6], 0], model.original_xy[[0, 5, 6], 0])
        np.testing.assert_array_equal(xy[:, 1], model.original_xy[:, 1])
        np.testing.assert_array_equal(visible[:, 1], model.original_visible[:, 1])
        self.assertEqual(labels[:, 0].tolist(), ["original", "manual", "interpolated", "interpolated", "manual", "original", "original"])
        self.assertTrue(model.dirty)
        self.assertTrue(model.undo())
        self.assertEqual(sorted(model.anchors[7]), [11])
        self.assertTrue(model.remove_anchor(7, 11))
        self.assertFalse(model.dirty)
        self.assertFalse(model.remove_anchor(7, 11))
        for args in ((99, 12, 1, 2), (7, 9, 1, 2), (7, 12, 100, 2), (7, 12, np.nan, 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                model.set_anchor(*args)

    def test_invisible_gaps_and_all_tail_modes(self):
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 20, 30)
        model.set_anchor(7, 13, 40, 30, False)
        model.set_anchor(7, 14, 50, 40)
        xy, visible, labels = model.preview(tail="stop")
        self.assertFalse(visible[2, 0])
        np.testing.assert_array_equal(xy[2, 0], [20, 30])
        self.assertEqual(labels[2, 0], "terminated")
        self.assertFalse(visible[3, 0])
        self.assertEqual(labels[3, 0], "manual")
        self.assertTrue(visible[4, 0])
        np.testing.assert_array_equal(xy[5:, 0], [[50, 40], [50, 40]])
        self.assertFalse(visible[5:, 0].any())
        xy, visible, labels = model.preview(tail="next", join_frame=16)
        np.testing.assert_allclose(xy[5, 0], (np.array([50, 40])+model.original_xy[6, 0])/2)
        self.assertTrue(visible[5, 0])
        np.testing.assert_array_equal(xy[6, 0], model.original_xy[6, 0])
        self.assertEqual(labels[6, 0], "original")
        with self.assertRaisesRegex(ValueError, "originally valid"):
            model.preview(tail="next", join_frame=15)
        model.set_anchor(7, 16, 55, 45, False)
        xy, visible, labels = model.preview(tail="next")  # No future valid join: no fabricated tail.
        self.assertFalse(visible[-1, 0])
        self.assertEqual(labels[-1, 0], "manual")

    def test_anchor_batches_are_atomic_and_use_one_undo_step(self):
        model = TrackEdits(self.tracks)
        for frame in (11, 13, 16):
            model.set_anchor(7, frame, frame, 30.)
        before = dict(model.anchors[7])
        undo_count = len(model._undo)
        self.assertEqual(model.set_anchor_visibility(7, [11, 16, 11], False), 2)
        self.assertEqual(len(model._undo), undo_count+1)
        self.assertEqual(model.anchors[7][11], (11., 30., False))
        self.assertEqual(model.anchors[7][13], before[13])
        self.assertEqual(model.set_anchor_visibility(7, [11, 16], False), 0)
        self.assertEqual(len(model._undo), undo_count+1)
        model.undo()
        self.assertEqual(model.anchors[7], before)
        with self.assertRaises(ValueError):
            model.set_anchor_visibility(7, [11, 12], False)
        with self.assertRaises(ValueError):
            model.remove_anchors(7, [11, 99])
        self.assertEqual(model.anchors[7], before)
        self.assertEqual(len(model._undo), undo_count)
        self.assertEqual(model.remove_anchors(7, [11, 16, 11]), 2)
        self.assertEqual(sorted(model.anchors[7]), [13])
        self.assertEqual(len(model._undo), undo_count+1)
        model.undo()
        self.assertEqual(model.anchors[7], before)

    def test_save_reload_uses_original_and_strips_external_fit_diagnostics(self):
        before = self.tracks.read_bytes()
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 20, 30)
        model.set_anchor(7, 14, 40, 35)
        output = model.save(tail="next", join_frame=16)
        self.assertEqual(output, self.folder/"manual/points.csv")
        self.assertEqual(self.tracks.read_bytes(), before)
        self.assertFalse(model.dirty)
        saved = json.loads(output.with_suffix(".json").read_text())
        self.assertEqual(saved["tracker"], "manual")
        self.assertFalse({"algorithm", "quality_file", "model"} & saved.keys())
        self.assertEqual(saved['warp_geometry'], {'old': True})
        self.assertEqual(saved["manual_edits"]["base_tracks_sha256"], file_digest(self.tracks))
        self.assertFalse(Path(saved["manual_edits"]["base_tracks"]).is_absolute())
        self.assertEqual([frame for frame, _ in point_groups(output, [7, 42])], list(range(10, 17)))
        loaded = TrackEdits(output)
        self.assertEqual(loaded.tracks, self.tracks)
        self.assertEqual(loaded.anchors, model.anchors)
        self.assertEqual(loaded.tail, "next")
        self.assertEqual(loaded.join_frame, 16)
        for a, b in zip(loaded.preview(loaded.tail, loaded.join_frame), model.preview("next", 16)):
            np.testing.assert_array_equal(a, b)
        loaded.remove_anchor(7, 14)
        loaded.save()
        self.assertEqual(self.history.call_args.args[0], [output, output.with_suffix(".json")])
        self.assertEqual(self.tracks.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "immutable"):
            loaded.save(self.tracks)

    def test_failed_pair_replace_restores_last_successful_save(self):
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 20, 30)
        output = model.save()
        sidecar = output.with_suffix(".json")
        before = output.read_bytes(), sidecar.read_bytes()
        model.set_anchor(7, 14, 30, 40)
        replace = Path.replace

        def fail_metadata(path, target):
            if path.name.endswith(".partial.json") and Path(target) == sidecar:
                raise OSError("simulated metadata replacement failure")
            return replace(path, target)

        with patch.object(Path, "replace", fail_metadata), self.assertRaisesRegex(OSError, "simulated"):
            model.save()
        self.assertEqual((output.read_bytes(), sidecar.read_bytes()), before)
        self.assertTrue(model.dirty)
        self.assertEqual(sorted(p.name for p in output.parent.iterdir()), ["points.csv", "points.json"])

    def add_pose_columns(self):
        from video_annotation.rgb_tracking.track_pose import WARP_FIELDS
        with self.tracks.open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = list(reader.fieldnames), list(reader)
        extra = ['rotation_degrees', 'scale', 'pose_valid', 'rotation_valid', 'scale_valid',
                 'fit_score', 'homography_valid', *WARP_FIELDS]
        for row in rows:
            frame = int(row['frame'])
            row.update(rotation_degrees='0.0', scale='1.0', pose_valid=row['visible'],
                       rotation_valid=row['visible'], scale_valid=row['visible'],
                       fit_score='0.987654321', homography_valid=row['visible'])
            H = np.eye(3)
            H[0, 2] = frame-10
            row.update(zip(WARP_FIELDS, map(str, H.ravel())))
        with self.tracks.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, *extra])
            writer.writeheader()
            writer.writerows(rows)
        metadata = json.loads(self.tracks.with_suffix('.json').read_text())
        metadata.update(query_points_xy=[[10., 21.], [25., 26.]], query_patches=[{'radius': 12.}, {'radius': 16.}],
                        pose_references={'7': {'frame': 10, 'query_xy': [10., 21.]},
                                         '42': {'frame': 10, 'query_xy': [25., 26.]}})
        self.tracks.with_suffix('.json').write_text(json.dumps(metadata))
        return {(int(row['frame']), int(row['point_id'])): row for row in rows}, extra

    def read_rows(self, path):
        with path.open(newline='') as stream:
            return {(int(row['frame']), int(row['point_id'])): row for row in csv.DictReader(stream)}

    def test_noop_save_preserves_all_pose_values_and_reloads(self):
        original, fields = self.add_pose_columns()
        model = TrackEdits(self.tracks)
        output = model.save()
        for key, row in self.read_rows(output).items():
            self.assertEqual({field: row[field] for field in fields},
                             {field: original[key][field] for field in fields})
        self.assertEqual(TrackEdits(output).active_point_ids, [7, 42])
        from video_annotation.rgb_tracking.track_pose import read_point_pose_tracks
        source = dict(width=100, height=80, fps=30., display_rotation_degrees=0)
        data = read_point_pose_tracks(output, source=source)
        self.assertEqual(data['rows_by_frame'][12][42]['homography_valid'], 1)
        self.assertEqual(data['supports'][42]['radius'], 16.)

    def test_final_occlusion_is_exclusive_cutoff_preserving_every_earlier_pose(self):
        original, fields = self.add_pose_columns()
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, *model.original_xy[1, 0], True)
        model.set_anchor(7, 14, 90., 70., False)
        xy, visible, _ = model.preview(tail='stop')
        np.testing.assert_array_equal(xy[:4, 0], model.original_xy[:4, 0])
        np.testing.assert_array_equal(visible[:4, 0], model.original_visible[:4, 0])
        self.assertFalse(visible[4:, 0].any())
        output = model.save(tail='stop')
        saved = self.read_rows(output)
        self.assertEqual([frame for frame, point in saved if point == 7], [10, 11, 12, 13])
        for key, row in saved.items():
            self.assertEqual({field: row[field] for field in fields},
                             {field: original[key][field] for field in fields})
        loaded = TrackEdits(output)
        self.assertEqual(loaded.track_policy['point_end_frames']['7'], 13)

    def test_moved_center_translates_its_pose_and_invalidates_fit_only(self):
        original, fields = self.add_pose_columns()
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 12, 40., 40.)
        saved = self.read_rows(model.save())
        self.assertEqual(saved[(12, 7)]['pose_valid'], '1')
        self.assertEqual(saved[(12, 7)]['fit_valid'], '0')
        self.assertEqual(saved[(12, 7)]['fit_score'], '')
        from video_annotation.rgb_tracking.track_pose import WARP_FIELDS
        matrix = np.array([float(saved[(12, 7)][key]) for key in WARP_FIELDS]).reshape(3, 3)
        mapped = matrix @ [10., 21., 1.]
        np.testing.assert_allclose(mapped[:2]/mapped[2], [40., 40.])
        for key, row in saved.items():
            if key != (12, 7):
                self.assertEqual({field: row[field] for field in fields},
                                 {field: original[key][field] for field in fields})

    def test_short_pose_gap_interpolates_support_and_respects_visibility(self):
        from video_annotation.rgb_tracking.track_pose import WARP_FIELDS
        self.add_pose_columns()
        rows = self.read_rows(self.tracks)
        for frame in (12, 13):
            row = rows[(frame, 7)]
            row.update({key: '' for key in WARP_FIELDS})
            row.update(pose_valid='0', homography_valid='0')
        fields = list(next(iter(rows.values())))
        with self.tracks.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader(); writer.writerows(rows.values())
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 12., 22.)
        model.set_anchor(7, 14, 17., 23.)
        saved = self.read_rows(model.save(pose_gap_frames=4))
        for frame in (12, 13):
            row = saved[(frame, 7)]
            self.assertEqual(row['homography_interpolated'], '1')
            matrix = np.array([float(row[key]) for key in WARP_FIELDS]).reshape(3, 3)
            mapped = matrix @ [10., 21., 1.]
            np.testing.assert_allclose(mapped[:2]/mapped[2], [float(row['x']), float(row['y'])], atol=1e-6)
        model.set_anchor(7, 13, 15., 22., False)
        saved = self.read_rows(model.save(pose_gap_frames=4))
        self.assertEqual(saved[(12, 7)]['pose_valid'], '0')

    def test_retained_tap_reappears_and_explicit_end_caps_storage(self):
        path = self.tracks.with_suffix('.json')
        meta = json.loads(path.read_text()); meta['tracker'] = 'tapnextpp'
        path.write_text(json.dumps(meta))
        model = TrackEdits(self.tracks, reacquire_seconds=0)
        xy, visible, _ = model.preview()
        self.assertTrue(visible[-1, 0])
        self.assertEqual(model.track_policy['point_storage_end_frames']['7'], 16)
        model.set_anchor(7, 14, *xy[4, 0], False)
        saved = self.read_rows(model.save(tail='stop'))
        self.assertEqual(max(frame for frame, identity in saved if identity == 7), 13)

    def test_delete_track_is_undoable_persistent_and_keeps_other_ids_and_pose(self):
        original, fields = self.add_pose_columns()
        model = TrackEdits(self.tracks)
        model.delete_track(7)
        self.assertTrue(model.dirty)
        self.assertEqual(model.active_point_ids, [42])
        self.assertFalse(model.preview()[1][:, 0].any())
        model.undo()
        self.assertFalse(model.dirty)
        self.assertEqual(model.active_point_ids, [7, 42])
        model.delete_track(7)
        output = model.save()
        metadata = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual(metadata['point_ids'], [42])
        self.assertEqual(metadata['manual_edits']['deleted_point_ids'], [7])
        self.assertEqual(metadata['query_patches'], [{'radius': 16.}])
        for key, row in self.read_rows(output).items():
            self.assertEqual(key[1], 42)
            self.assertEqual({field: row[field] for field in fields},
                             {field: original[key][field] for field in fields})
        self.assertEqual(TrackEdits(output).active_point_ids, [42])
        self.assertFalse(TrackEdits(output).dirty)
        self.assertEqual(len(list(point_groups(output, [42], metadata))), 7)

    def test_qa_versions_stay_json_reopen_and_preserve_original_and_native_centers(self):
        from tests._fixtures import make_video
        from video_annotation.rgb_tracking.track_json import load_tracks_json, materialize_tracks
        make_video(self.video, width=100, height=80, count=17)
        path = self.tracks.with_suffix('.json')
        meta = json.loads(path.read_text())
        meta['source_file_stat'] = [self.video.stat().st_size, self.video.stat().st_mtime_ns]
        path.write_text(json.dumps(meta))
        original, _ = self.add_pose_columns()
        before = self.tracks.read_bytes()
        model = TrackEdits(self.tracks)
        model.set_anchor(7, 11, 12., 23.)
        model.set_anchor(7, 14, 18., 24.)
        outputs = model.save_versions(self.folder/'qa', step=8,
                                      review={'uncertain_intervals': []})
        self.assertEqual(self.tracks.read_bytes(), before)
        for key in ('interpolated', 'smoothed'):
            value = load_tracks_json(Path(outputs[key]))
            self.assertEqual(value['kind'], 'rgb_track_collection')
            self.assertEqual(len(value['tracks']), 2)
        saved = TrackEdits(Path(outputs['smoothed']))
        xy = saved.preview()[0]
        np.testing.assert_allclose(xy[1, 0], [12., 23.])
        rows = self.read_rows(materialize_tracks(Path(outputs['smoothed'])))
        self.assertEqual(float(rows[(11, 7)]['qa_unsmoothed_x']), 12.)
        self.assertEqual(json.loads(Path(outputs['edits']).read_text())['backtrack_step'], 4)

    def test_deleting_all_tracks_saves_and_reopens_an_empty_review(self):
        model = TrackEdits(self.tracks)
        for point in model.point_ids:
            model.delete_track(point)
        output = model.save()
        metadata = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual(metadata['point_ids'], [])
        self.assertEqual(metadata['point_rows'], 0)
        self.assertEqual(len(list(point_groups(output, [], metadata))), 7)
        self.assertEqual(TrackEdits(output).active_point_ids, [])
        from video_annotation.rgb_tracking.track_pose import read_point_pose_tracks
        data = read_point_pose_tracks(output, source=dict(width=100, height=80, fps=30., display_rotation_degrees=0))
        self.assertTrue(all(not rows for rows in data['rows_by_frame'].values()))

    def test_saved_and_released_mask_paths_still_resolve_to_original_support(self):
        import shutil
        from video_annotation.rgb_tracking.publication import export_ready_tracks
        self.add_pose_columns()
        mask = self.folder/'reference_mask.png'
        mask.write_bytes(b'identity-only mask fixture; no decoding in this test')
        sidecar = self.tracks.with_suffix('.json')
        metadata = json.loads(sidecar.read_text())
        metadata['query_patches'][0]['mask'] = mask.name
        sidecar.write_text(json.dumps(metadata))
        output = TrackEdits(self.tracks).save()
        saved = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual((output.parent/saved['query_patches'][0]['mask']).resolve(), mask)
        destination = self.folder.with_name(self.folder.name+'-release')
        self.addCleanup(lambda: shutil.rmtree(destination, ignore_errors=True))
        export_ready_tracks(self.folder, 'manual/points.csv', destination)
        released = destination/'manual/points.json'
        saved = json.loads(released.read_text())
        self.assertEqual((released.parent/saved['query_patches'][0]['mask']).resolve(), mask)

    def test_per_frame_mask_pointers_rebase_without_changing_original_assets(self):
        mask = self.folder/'frame.npz'
        np.savez_compressed(mask, out_obj_ids=np.array([42]),
                            out_binary_masks=np.zeros((1, 80, 100), bool))
        rows = self.read_rows(self.tracks)
        for row in rows.values():
            row['mask'] = json.dumps({'path':mask.name, 'format':'sam3', 'object_id':42,
                                      'frame':int(row['frame'])}) if row['point_id'] == '42' else ''
        with self.tracks.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, list(next(iter(rows.values()))))
            writer.writeheader(); writer.writerows(rows.values())
        before = mask.read_bytes()
        output = TrackEdits(self.tracks).save()
        for (frame, identity), row in self.read_rows(output).items():
            if identity == 42:
                pointer = json.loads(row['mask'])
                self.assertEqual((output.parent/pointer['path']).resolve(), mask)
        self.assertEqual(mask.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
