"""Independent SAM reference times and queue dispatch; no model or GPU."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tests._fixtures import make_video
from video_annotation.common.frame_reader import close_frame_readers
from video_annotation.common.source_paths import video_key
from video_annotation.mask_tracking.annotations import MaskController, read_reference
from video_annotation.mask_tracking.backends import MaskResult, _respect_object_starts
from video_annotation.mask_tracking.labeler import MaskLabeler
from video_annotation.mask_tracking.workflow import Processor
from video_annotation.rgb_tracking.tapnextpp import ROOT


class Value:
    def __init__(self, value): self.value = value
    def get(self): return self.value


class FakeBackend:
    def __init__(self, *args, **kwargs): pass
    def provenance(self): return {'checkpoint': 'fixture', 'source_revision': 'fixture'}
    def environment(self): return {'fake_backend': True}
    def track(self, resource, reference_frame, prompt, **kwargs):
        for index, path in enumerate(sorted(resource.glob('*.jpg'))):
            shape = cv2.imread(str(path)).shape[:2]
            masks = {}
            for item in prompt:
                mask = np.zeros(shape, bool)
                x, y = np.rint(item['points_xy'][0]).astype(int)
                mask[y-2:y+3, x-2:x+3] = True
                masks[item['object_id']] = mask
            yield MaskResult(index, masks)


class SamFrameStartsTests(unittest.TestCase):
    def setUp(self):
        data = tempfile.TemporaryDirectory(dir=ROOT/'data')
        output = tempfile.TemporaryDirectory(dir=ROOT/'outputs')
        self.addCleanup(data.cleanup); self.addCleanup(output.cleanup)
        self.data, self.output = Path(data.name), Path(output.name)
        # Canonical references mirror the exact source key, independent of source_root.
        references = ROOT/'data/reference/rgb'/video_key(self.data/'clip.mp4').parent
        self.addCleanup(shutil.rmtree, references, True)
        self.addCleanup(close_frame_readers)
        self.video = make_video(self.data/'clip.mp4', count=7)

    def test_frame_seek_keeps_masks_and_does_not_move_saved_reference(self):
        controller = MaskController([self.video], frame=1, source_root=self.data)
        first = np.zeros((48, 64), bool); first[8:20, 12:24] = True
        second = np.zeros_like(first); second[25:35, 35:48] = True
        controller.edit({'mask': first}); controller.save()
        first_id, first_path = controller.roi_id, controller.reference_file
        controller.load_frame(4)
        self.assertNotEqual(controller.roi_id, first_id)
        self.assertEqual(controller.prompt, {})
        controller.edit({'mask': second})
        second_id = controller.roi_id
        controller.load_frame(1)
        self.assertEqual(controller.roi_id, first_id)
        self.assertEqual(controller.unsaved_frames, [4])
        np.testing.assert_array_equal(controller.region_mask(), first)
        controller.load_frame(4)
        self.assertEqual(controller.roi_id, second_id)
        np.testing.assert_array_equal(controller.region_mask(), second)
        controller.save()
        self.assertEqual(controller.unsaved_frames, [])
        self.assertEqual(json.loads(first_path.read_text())['frame'], 1)
        self.assertEqual(read_reference(self.video, second_id, source_root=self.data)['frame'], 4)
        controller.load_frame(5); controller.load_frame(6)
        self.assertEqual(controller.roi_id, '3')  # Merely scrubbing reserves no IDs.

    def test_joint_export_has_empty_late_object_before_its_reference(self):
        controller = MaskController([self.video], frame=1, source_root=self.data)
        controller.edit({'bbox_xywh': [10, 8, 14, 12]}); controller.save()
        controller.load_frame(4)
        controller.edit({'bbox_xywh': [35, 24, 14, 12]}); controller.save()
        processor = Processor('sam31', source_root=self.data, backend_factory=FakeBackend,
                              options={'cleanup_area': 0, 'objects_per_pass': 1})
        paths = {'tracks': self.data/'prediction/track', 'overlay': self.output/'mask.mp4',
                 'profile': self.output/'profile.json'}
        with patch.object(processor, '_identity', return_value=['fixture', None]), \
             patch('video_annotation.mask_tracking.workflow.artifact_paths', return_value=paths):
            result = processor.process_many(self.video)
        export = Path(result['output'])
        metadata = json.loads((export/'metadata.json').read_text())
        self.assertEqual(metadata['frames'], [1, 2, 3, 4, 5, 6])
        self.assertEqual(metadata['object_references']['2']['frame'], 4)
        for frame in (1, 3, 4, 6):
            with np.load(export/f'{frame:06d}.npz') as data:
                ids = list(data['out_obj_ids'])
                self.assertTrue(data['out_binary_masks'][ids.index(1)].any())
                self.assertEqual(bool(data['out_binary_masks'][ids.index(2)].any()), frame >= 4)
        masks = {1: np.ones((2, 2), bool), 2: np.ones((2, 2), bool)}
        native = MaskResult(1, masks, {1: .9, 2: .8})
        self.assertEqual(set(_respect_object_starts(native, {1: 0, 2: 3}, 'forward').masks), {1})
        self.assertIs(_respect_object_starts(native, {1: 0, 2: 3}, 'both'), native)

    def test_embedded_batch_uses_host_queue(self):
        gui = MaskLabeler.__new__(MaskLabeler)
        gui.controller = SimpleNamespace(_idle=Mock(), dirty=False, unsaved_frames=[], videos=[self.video])
        gui.owner = SimpleNamespace(processing_videos=lambda: (self.video,))
        gui.processor = SimpleNamespace(process_all=Mock(return_value={'output': 'done'}))
        gui.joint_var, gui.skip_existing_var = Value(True), Value(True)
        gui.queued_prompts = []; gui.overlay_fps = 120; gui.max_width = 960
        gui.cancel = SimpleNamespace(is_set=lambda: False); gui.events = Mock()
        gui._launch = lambda fn: fn()
        gui.start_batch('render')
        self.assertEqual(gui.processor.process_all.call_args.args[0], (self.video,))
        self.assertEqual(gui.processor.process_all.call_args.kwargs['mode'], 'render')

    def test_embedded_navigation_and_completion_delegate_to_shared_host(self):
        gui = MaskLabeler.__new__(MaskLabeler)
        second = self.data/'other.mp4'
        gui.controller = SimpleNamespace(index=0, videos=[self.video, second], finished=False)
        gui.owner = SimpleNamespace(select_video=Mock(return_value=True))
        gui.status = Mock(); gui.save = Mock(); gui.track_var = Value(False)
        gui.navigate(1)
        gui.owner.select_video.assert_called_once_with(second)
        gui.owner.select_video.reset_mock()
        gui.save_next()
        gui.save.assert_called_once()
        gui.owner.select_video.assert_called_once_with(second)
        gui.controller.index = 1
        gui.advance_video()
        self.assertTrue(gui.controller.finished)
        gui.controller.frame = 2; gui.controller.unsaved_frames = [2, 4]
        gui.messages = SimpleNamespace(askyesno=Mock(return_value=False)); gui.root = Mock()
        self.assertFalse(gui.confirm_other_frame_drafts())
        self.assertIn('4', gui.messages.askyesno.call_args.args[1])


if __name__ == '__main__': unittest.main()
