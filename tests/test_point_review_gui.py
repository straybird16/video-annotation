"""Focused model-free checks for review loss display and source-time policy."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch,PropertyMock

import numpy as np

from video_annotation.rgb_tracking.review_gui import TrackReview, review_sources


class Value:
    def __init__(self, value): self.value = value
    def get(self): return self.value
    def set(self, value): self.value = value


class PointReviewLossTests(unittest.TestCase):
    def test_review_lists_models_separately_from_saved_edits(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = [folder/name for name in (
                "klt-template/adaptive/points.csv", "klt-template/adaptive/physical/points.csv",
                "tapnextpp/points.csv", "categorized/tracks.json", "ostrack/tracks.json",
                "ostrack/guarded-accel40/tracks.json", "categorized/sam31/tracks.json",
                "klt-template/adaptive/corrected/points.csv")]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertCountEqual(review_sources(folder).values(), paths[:4])
            self.assertCountEqual(review_sources(folder, boxes=True).values(), paths[4:7])

    def test_filter_and_single_track_preserve_other_ids_and_seek_later_starts(self):
        review = TrackReview.__new__(TrackReview)
        review.model = SimpleNamespace(point_ids=[8, 2, 17], query_frames=[0, 5, 0],
                                       frames=np.arange(10), deleted_ids=set())
        review.require_model = lambda: review.model
        review.points, review.feature_picker, review.canvas, review.seek = Mock(), Mock(), Mock(), Mock()
        review.point_var, review.feature_var = Value("8"), Value("Planar patch")
        review.feature_ids = {"Planar patch": [8, 17], "3D point": [2]}
        review.frame_index, review.only_selected = 0, Value(False)
        review.sync_tracks()
        self.assertEqual(review.visible_columns(), [0, 2])
        review.only_selected.set(True)
        self.assertEqual(review.visible_columns(), [0])
        review.feature_var.set("3D point")
        review.select_type()
        review.seek.assert_called_once_with(5)
        self.assertEqual(review.visible_columns(), [1])
        self.assertEqual(review.model.point_ids, [8, 2, 17])

    def test_points_and_boxes_advance_only_after_single_track_corrections(self):
        from video_annotation.mask_tracking.object_review import BoxTrackReview
        for cls in (TrackReview, BoxTrackReview):
            review = cls.__new__(cls)
            review.model = SimpleNamespace(point_ids=[7], frames=np.arange(12), status="",
                                           set_anchor=Mock(), set_box_anchor=Mock())
            review.require_model = lambda: review.model
            review.sync_anchors, review.refresh_preview = Mock(), Mock()
            review.point_var, review.status, review.frame_index = Value("7"), Value(""), 2
            review.only_selected, review.visible_var = Value(False), Value(True)
            review.auto_advance, review.advance_var = Value(True), Value("4")
            commit = (lambda: review.set_anchor([1, 2])) if cls is TrackReview else (
                lambda: review.commit_box([1, 2, 3, 4]))
            commit()
            review.refresh_preview.assert_called_once_with(frame=None)
            review.only_selected.set(True)
            commit()
            review.refresh_preview.assert_called_with(frame=6)
            review.advance_var.set("0")
            with self.assertRaisesRegex(ValueError, "positive"):
                commit()
            self.assertEqual(review.refresh_preview.call_count, 2)

    def test_delete_track_refreshes_selection_and_is_undoable(self):
        review = TrackReview.__new__(TrackReview)
        deleted = set()
        review.model = SimpleNamespace(delete_track=lambda identity: deleted.add(identity))
        review.require_model = lambda: review.model
        review.selected_point = lambda: (7, 0)
        review.refresh_preview, review.status = Mock(), Value('')
        review.delete_track()
        self.assertEqual(deleted, {7})
        review.refresh_preview.assert_called_once_with()
        self.assertIn('Ctrl+Z', review.status.get())

    def test_empty_selection_draws_source_frame_without_a_track_marker(self):
        review = self.review_canvas([False, False])
        review.point_var = Value('')
        review.redraw()
        review.canvas.create_image.assert_called_once()
        review.canvas.create_oval.assert_not_called()
        self.assertIn('all tracks deleted', review.canvas.create_text.call_args.kwargs['text'])

    def test_render_unchanged_predictions_keeps_loaded_pose_file_without_manual_save(self):
        from video_annotation.rgb_tracking.tapnextpp import ROOT
        review = TrackReview.__new__(TrackReview)
        tracks = ROOT/'data/pseudo-ground-truths/point_tracks/example/points.csv'
        review.model = SimpleNamespace(input_tracks=tracks, output=None)
        review.require_model = lambda: review.model
        review.last_saved_path, review.show_pose = tracks, Value(True)
        review.owner = SimpleNamespace(overlay_fps=120, max_width=1280, capture_render_settings=Mock(
            return_value=dict(overlay_fps=24, max_width=640, render_options={'pose_alpha':.4})))
        review.save = Mock(side_effect=AssertionError('rendering must not discard saved poses'))
        review.launch_output, review.events = Mock(), Mock()
        review.cancel = SimpleNamespace(is_set=lambda: False)
        with patch.object(TrackReview, 'dirty', new_callable=PropertyMock, return_value=False), \
             patch('video_annotation.rgb_tracking.render.render_tracks') as render:
            review.render()
            review.launch_output.call_args.args[0]()
        self.assertEqual(render.call_args.args[0], Path(tracks))
        self.assertEqual(render.call_args.kwargs['fps'], 24)
        self.assertEqual(render.call_args.kwargs['max_width'], 640)
        self.assertEqual(render.call_args.kwargs['render_options'], {'pose_alpha':.4, 'show_pose':True})
        review.save.assert_not_called()

    def test_batch_render_snapshots_current_fields_and_review_pose_switch_before_worker(self):
        review = TrackReview.__new__(TrackReview)
        fields = dict(overlay_fps=None, max_width=960, render_options={'pose_alpha':.4, 'show_pose':False})
        review.owner = SimpleNamespace(capture_render_settings=Mock(return_value=fields))
        review.master_dir, review.track_name, review.render_dir = Value("tracks"), Value("corrected/points.csv"), Value("")
        review.require_idle, review.launch_output, review.cancel = Mock(), Mock(), Mock()
        review.show_pose = Value(True)
        review.batch_output("render")
        review.owner.capture_render_settings.assert_called_once_with()
        self.assertFalse(fields["render_options"]["show_pose"])
        review.show_pose.set(False)
        fields["render_options"]["pose_alpha"] = .8
        with patch("video_annotation.rgb_tracking.publication.render_named_tracks") as render:
            review.launch_output.call_args.args[0]()
        self.assertIsNone(render.call_args.kwargs["fps"])
        self.assertEqual(render.call_args.kwargs["max_width"], 960)
        self.assertEqual(render.call_args.kwargs["render_options"], {'pose_alpha':.4, 'show_pose':True})

    def test_invalid_render_settings_do_not_save_dirty_edits(self):
        review = TrackReview.__new__(TrackReview)
        review.require_model, review.save, review.launch_output = Mock(), Mock(), Mock()
        review.owner = SimpleNamespace(capture_render_settings=Mock(side_effect=ValueError("Invalid FPS")))
        with patch.object(TrackReview, "dirty", new_callable=PropertyMock, return_value=True), \
                self.assertRaisesRegex(ValueError, "Invalid FPS"):
            review.render()
        review.save.assert_not_called()
        review.launch_output.assert_not_called()

    def test_saving_from_original_requires_consent_and_declining_also_stops_render(self):
        with TemporaryDirectory() as temp, \
                patch("video_annotation.rgb_tracking.review_gui.messagebox.askyesno") as confirm, \
                patch.object(TrackReview, "dirty", new_callable=PropertyMock, return_value=True):
            for file, mode, folder in (("points.csv", "Named track", "corrected"),
                                       ("tracks.json", "Separate copy", "manual")):
                base = Path(temp) / file
                saved = base.parent / folder / file
                saved.parent.mkdir()
                saved.touch()
                review = TrackReview.__new__(TrackReview)
                review.model = SimpleNamespace(public_input=base, public_tracks=base, save=Mock(return_value=saved),
                                               frames=[5], active_point_ids=[1], status="")
                review.require_model = lambda: review.model
                review.owner = SimpleNamespace(capture_render_settings=Mock(return_value=dict(
                    overlay_fps=24, max_width=640, render_options={})))
                review.save_mode, review.track_name = Value(mode), Value("corrected/points.csv")
                review.status, review.point_var, review.frame_index = Value(""), Value("1"), 0
                review.selected_point, review.tail_options = lambda: (1, 0), lambda: ("keep", None)
                review.load_path, review.seek, review.launch_output = Mock(), Mock(), Mock()
                review.apply_reacquisition_policy = Mock()
                confirm.return_value = False
                review.render()
                self.assertEqual(confirm.call_args.kwargs["default"], "no")
                self.assertIn(str(saved), confirm.call_args.kwargs["detail"])
                review.model.save.assert_not_called()
                review.load_path.assert_not_called()
                review.launch_output.assert_not_called()
                confirm.return_value = True
                self.assertEqual(review.save(), saved)
                review.model.save.assert_called_once_with(output=saved, tail="keep", join_frame=None)
                review.model.public_input = saved
                confirm.reset_mock()
                self.assertEqual(review.save(), saved)
                confirm.assert_not_called()

    def review_canvas(self, visible, original_visible=None):
        review = TrackReview.__new__(TrackReview)
        count = len(visible)
        xy = np.array([[[20.+frame, 20.]] for frame in range(count)])
        original = np.ones((count, 1), bool) if original_visible is None else np.asarray(original_visible, bool)[:, None]
        review.model = SimpleNamespace(width=100, height=80, frames=np.arange(count), point_ids=[7],
            original_xy=xy.copy(), original_visible=np.ones_like(original), original_lifecycle_visible=original)
        review.preview_data = xy, np.asarray(visible, bool)[:, None], np.full((count, 1), 'manual')
        review.cache = SimpleNamespace(get=lambda frame: np.zeros((80, 100, 3), np.uint8))
        review.frame_index, review.closed, review.drag_xy = count-1, False, None
        review.point_var, review.trail_var = Value('7'), Value('30')
        review.only_selected, review.show_trail = Value(False), Value(True)
        review.canvas = Mock()
        review.canvas.winfo_width.return_value = 100
        review.canvas.winfo_height.return_value = 80
        review.Image = SimpleNamespace(fromarray=lambda array: SimpleNamespace(resize=lambda *args: object()),
                                       Resampling=SimpleNamespace(BILINEAR=0))
        review.ImageTk = SimpleNamespace(PhotoImage=lambda *args, **kwargs: object())
        return review

    def test_ended_points_hide_native_ghost_markers_labels_and_trails(self):
        review = self.review_canvas([True, True, False, False])
        review.redraw()
        review.canvas.create_oval.assert_not_called()
        review.canvas.create_line.assert_not_called()
        labels = {call.kwargs["text"] for call in review.canvas.create_text.call_args_list}
        self.assertEqual(labels, {"Source frame 3 · track 7 · manual"})

    def test_recovered_point_trails_start_after_latest_loss_and_native_stays_ended(self):
        review = self.review_canvas([True, True, False, True, True], [True, True, False, False, False])
        review.redraw()
        self.assertEqual(review.canvas.create_oval.call_count, 1)  # Amber manual recovery only.
        self.assertEqual(review.canvas.create_line.call_count, 1)  # Frames 3 -> 4 only.
        line = review.canvas.create_line.call_args.args
        np.testing.assert_allclose(line, [23., 20., 24., 20.])

    def test_hidden_point_can_preview_a_new_recovery_anchor(self):
        review = self.review_canvas([True, False, False])
        review.drag_xy = [40., 35.]
        review.redraw()
        self.assertEqual(review.canvas.create_oval.call_count, 1)
        review.canvas.create_line.assert_not_called()
        labels = {call.kwargs["text"] for call in review.canvas.create_text.call_args_list}
        self.assertEqual(labels, {"7", "Source frame 2 · track 7 · manual"})

    def test_grace_applies_to_model_and_future_runs_without_overlay_fps(self):
        review = TrackReview.__new__(TrackReview)
        model = SimpleNamespace(reacquire_seconds=.5, dirty=False, tail='keep', join_frame=None)
        model.set_reacquire_seconds = Mock(side_effect=lambda value: setattr(model, 'reacquire_seconds', value))
        review.model, review.require_model = model, lambda: model
        review.reacquire_var, review.status = Value('0.25'), Value('')
        review.owner = SimpleNamespace(processor=SimpleNamespace(reacquire_seconds=.5), overlay_fps=720)
        review.refresh_preview = Mock()
        review.tail_options = lambda: ('keep', None)
        self.assertTrue(review.dirty)
        review.apply_reacquisition_policy()
        model.set_reacquire_seconds.assert_called_once_with(.25)
        self.assertEqual(review.owner.processor.reacquire_seconds, .25)
        self.assertFalse(review.dirty)
        review.refresh_preview.assert_called_once_with()
        for value in ('bad', '-1', 'nan', 'inf'):
            review.reacquire_var.set(value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite nonnegative'):
                review.apply_reacquisition_policy()

    def test_optional_pose_uses_shared_renderer_keeps_centers_and_source_cache(self):
        review=self.review_canvas([True,True])
        image=np.zeros((80,100,3),np.uint8)
        review.cache.get=lambda frame:image
        row=dict(x=21.,y=20.,visible=1,valid=1,homography_valid=1)
        review.pose_data=dict(supports={7:dict(radius=12)},rows_by_frame={1:{7:row}})
        review.show_pose=Value(True)
        review.owner=SimpleNamespace(render_options={'pose_alpha':.7})
        with patch('video_annotation.pose.overlay.draw_point_pose_rows',create=True) as draw:
            draw.side_effect=lambda frame,*args,**kwargs:frame.fill(255)
            review.redraw()
        self.assertEqual(review.canvas.create_oval.call_count,2)  # Native + manual centers stay present.
        self.assertEqual(draw.call_args.args[1],{7:row})
        self.assertFalse(np.any(image))
        self.assertFalse(draw.call_args.kwargs['render_options']['pose_labels'])
        review.preview_data[0][1,0]=[30.,20.]
        self.assertEqual(review.pose_preview_rows(1),{})  # A moved manual center cannot inherit its old H.
        review.preview_data[0][1,0]=[21.,20.]
        review.drag_xy=[23.,20.]
        self.assertEqual(review.pose_preview_rows(1),{})


if __name__ == '__main__':
    unittest.main()
