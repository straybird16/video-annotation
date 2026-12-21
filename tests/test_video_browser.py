"""Model-free video library/queue and point-host dispatch smoke checks."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

from video_annotation.rgb_tracking.video_browser import VideoSelection
from video_annotation.rgb_tracking.labeler import PointLabeler
from video_annotation.rgb_tracking.session import settings_snapshot, save_settings, load_settings
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.workflow import Processor


class VideoBrowserTests(unittest.TestCase):
    def test_queue_is_explicit_and_never_changes_library(self):
        selection = VideoSelection([str(ROOT/'data/one.mp4'), str(ROOT/'data/two.mp4'), str(ROOT/'data/three.mp4')])
        library = selection.videos
        selection.add([str(ROOT/'data/three.mp4'), str(ROOT/'data/one.mp4'), str(ROOT/'data/three.mp4')])
        self.assertEqual(selection.processing_videos(), library)
        selection.scope = 'queue'
        self.assertEqual(selection.processing_videos(), (ROOT/'data/three.mp4', ROOT/'data/one.mp4'))
        selection.remove([str(ROOT/'data/one.mp4')])
        self.assertEqual(selection.videos, library)
        snapshot = selection.snapshot()
        with self.assertRaises(ValueError):selection.restore({**snapshot, 'queued':[str(ROOT/'data/missing.mp4')]})
        self.assertEqual(selection.snapshot(), snapshot)
        selection.queued.clear()
        with self.assertRaisesRegex(ValueError, 'empty'):selection.processing_videos()

    def test_session_queue_roundtrip_is_data_local(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as folder:
            video = ROOT/'data/videos/rgb/collection/one.mp4'
            selection = VideoSelection([video]); selection.add([video]); selection.scope='queue'
            value = settings_snapshot(Processor(backend='klt-template'), video_selection=selection.snapshot())
            loaded = load_settings(save_settings(Path(folder)/'session.json', value))
            self.assertEqual(loaded['video_selection'], dict(
                queued=['data/videos/rgb/collection/one.mp4'], scope='queue',
                selected='data/videos/rgb/collection/one.mp4'))
            with self.assertRaises(ValueError):
                settings_snapshot(Processor(backend='klt-template'), video_selection={
                    'queued':[str(ROOT/'outputs/wrong.mp4')], 'scope':'queue', 'selected':None})

    def test_select_video_checks_unsaved_views_and_notifies_each_initialized_tab(self):
        videos=[ROOT/'data/one.mp4', ROOT/'data/two.mp4']
        controller=SimpleNamespace(videos=videos, index=0, busy=False, video=videos[0])
        def load(index):controller.index=index; controller.video=videos[index]
        controller.load=Mock(side_effect=load)
        views=[SimpleNamespace(can_leave=Mock(return_value=True), video_selected=Mock()) for _ in range(3)]
        host=SimpleNamespace(controller=controller, review=views[0], pose_view=views[1], mask_review=views[2],
            mask_labeler=None, _discard=Mock(return_value=True), show=Mock())
        self.assertTrue(PointLabeler.select_video(host, videos[1]))
        for view in views:view.video_selected.assert_called_once_with(videos[1])
        controller.index=0;controller.video=videos[0]
        views[1].can_leave.return_value=False
        self.assertFalse(PointLabeler.select_video(host, videos[1]))
        self.assertEqual(controller.load.call_count,1)

    def test_batch_uses_selected_queue_without_filtering_controller(self):
        videos=[ROOT/'data/one.mp4', ROOT/'data/two.mp4']
        selection=VideoSelection(videos);selection.add([videos[1]]);selection.scope='queue'
        host=SimpleNamespace(controller=SimpleNamespace(busy=False,dirty=False,videos=videos),
            processor=SimpleNamespace(process_all=Mock(return_value={})), select_motion=Mock(),
            processing_videos=selection.processing_videos, overlay_fps=120,max_width=1280,
            render_options={}, review=None, cancel=SimpleNamespace(is_set=lambda:False),
            events=SimpleNamespace(put=Mock()), tracker_description=lambda:'KLT')
        host.apply_render_settings = Mock(side_effect=lambda:setattr(host, 'overlay_fps', 90))
        host.tracking_processor = Mock(return_value=host.processor)
        host._launch_job=lambda call, **kwargs:call()
        PointLabeler.start_batch(host,'render')
        self.assertEqual(host.processor.process_all.call_args.args,((videos[1],),))
        self.assertEqual(host.processor.process_all.call_args.kwargs['overlay_fps'],90)
        host.apply_render_settings.assert_called_once_with()
        host.tracking_processor.assert_called_once_with(for_processing=False)
        host.select_motion.assert_not_called()
        self.assertEqual(host.controller.videos,videos)


if __name__=='__main__':unittest.main()
