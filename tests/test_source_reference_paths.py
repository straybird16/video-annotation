"""Model-free source-owned reference paths and deterministic legacy fallback."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_annotation.common.source_paths import video_key
from video_annotation.rgb_tracking import annotations as points
from video_annotation.rgb_tracking.reference_store import collection_root, reference_location, existing_references
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE
from video_annotation.mask_tracking import annotations as masks


class SourceReferencePathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT/'data/videos/rgb' if (ROOT/'data/videos/rgb').is_dir() else ROOT/'data')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.rgb = ROOT/'data/videos/rgb'
        self.rgb.mkdir(parents=True, exist_ok=True)
        self.collection = self.rgb/self.folder.name
        self.collection.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.collection, True)
        self.video = self.collection/'ball_02/ball_02.mp4'
        self.video.parent.mkdir(parents=True)
        self.video.touch()
        self.source = dict(width=96, height=80, number_of_frames=10, fps=30., display_rotation_degrees=0)
        self.image = np.zeros((80, 96, 3), np.uint8)
        for module in (points, masks):
            probe = patch.object(module, 'probe_video', return_value=(self.source, {}))
            probe.start(); self.addCleanup(probe.stop)
        self.addCleanup(shutil.rmtree, ROOT/'data/reference/rgb'/self.folder.name, True)
        self.addCleanup(shutil.rmtree, ROOT/'data/reference/rgb'/('_legacy_'+self.folder.name), True)

    def point_copy(self, path, x=32):
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(kind='rgb_point_reference', source=os.path.relpath(self.video, path.parent),
                        width=96, height=80, coordinate_space=DISPLAY_COORDINATE_SPACE, display_rotation_degrees=0)
        path.with_suffix('.json').write_text(json.dumps(metadata))
        path.write_text(f'frame,point_id,x,y,radius,mask\n4,0,{x},32,16,\n')
        return path

    def mask_copy(self, path, x=20):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(source=os.path.relpath(self.video, path.parent), frame=4,
            width=96, height=80, coordinate_space=DISPLAY_COORDINATE_SPACE, display_rotation_degrees=0,
            prompt=dict(object_id=1, bbox_xywh=[x, 20, 20, 20]))))
        return path

    def test_parent_child_roots_share_exact_point_and_mask_paths(self):
        expected = ROOT/'data/reference/rgb'/self.folder.name/'ball_02/ball_02.mp4/points.csv'
        region = np.zeros((80,96), bool); region[25:42, 25:42] = True
        first = points.save_reference(self.video, 1, [[32,32], [60,40]], 96, 80,
            patches=[dict(radius=16,mask=region),dict(radius=12)], point_frames=[1,6],
            source_root=self.collection)
        self.assertEqual(Path(first['_reference_path']), expected)
        for selected in (self.rgb, self.collection, self.video.parent):
            self.assertEqual(points.reference_path(self.video, selected), expected)
            loaded = points.read_reference(self.video, 96, 80, source=self.source, source_root=selected)
            self.assertEqual(loaded['point_frames'], [1,6])
            self.assertEqual(loaded['point_ids'], [0,1])
            self.assertTrue((expected.parent/loaded['patches'][0]['mask']).is_file())
            self.assertEqual(collection_root(self.video, selected), self.rgb)
        controller = masks.MaskController([self.video], reader=lambda *_: self.image.copy(), source_root=self.video.parent)
        controller.edit(dict(mask=region))
        saved = controller.save()
        mask_path = expected.parent/'masks/1/reference.json'
        self.assertEqual(Path(saved['_reference_path']), mask_path)
        self.assertEqual(masks.saved_references(self.video, source_root=self.collection), {'1':mask_path})
        self.assertEqual(masks.saved_references(self.video, source_root=self.rgb), {'1':mask_path})

    def test_exact_paths_distinguish_stems_directories_and_extensions(self):
        other = self.collection/'other/ball_02.mp4'; other.parent.mkdir(); other.touch()
        extension = self.video.with_suffix('.mov'); extension.touch()
        self.assertEqual(video_key(self.video), Path(self.folder.name)/'ball_02/ball_02.mp4')
        self.assertEqual(len({video_key(v) for v in (self.video, other, extension)}), 3)
        self.assertEqual(len({points.sequence_id(v) for v in (self.video, other, extension)}), 3)
        self.assertEqual(len({reference_location(v, 'points') for v in (self.video, other, extension)}), 3)
        outside = tempfile.TemporaryDirectory(dir=ROOT/'data')
        self.addCleanup(outside.cleanup)
        external = Path(outside.name)/'outside.mp4'; external.touch()
        self.assertEqual(video_key(external), Path('_data')/external.relative_to(ROOT/'data'))
        with patch.object(points, 'video_frames', side_effect=lambda *_args, **_kw: iter([self.image, self.image])):
            self.assertEqual(set(points.discover_videos(self.collection)), {self.video, other, extension})

    def test_legacy_points_are_root_independent_and_conflicts_are_explicit(self):
        base = ROOT/'data/reference/rgb'/('_legacy_'+self.folder.name)
        first = self.point_copy(base/'a/points/ball_02.csv')
        self.assertIn(first.with_suffix('.json'), existing_references(self.video, 'points'))
        self.assertEqual(points.reference_path(self.video, self.video.parent), first.with_suffix('.json'))
        archived = self.point_copy(reference_location(self.video, 'points').parent/'alternates/old/points.csv', x=44)
        self.assertNotIn(archived.with_suffix('.json'), existing_references(self.video, 'points'))
        loaded = points.read_reference(self.video, 96, 80, source=self.source, source_root=self.rgb)
        self.assertEqual(loaded['point_frames'], [4])
        second = self.point_copy(base/'deep/b/points/ball_02.csv', x=33)
        with self.assertRaisesRegex(ValueError, 'Conflicting legacy points'):
            points.reference_path(self.video, self.collection)
        with self.assertRaisesRegex(ValueError, 'Conflicting legacy points'):
            points.save_reference(self.video, 4, [[32,32]], 96, 80, source_root=self.collection)
        canonical = self.point_copy(reference_location(self.video, 'points'))
        self.assertEqual(points.reference_path(self.video, self.rgb), canonical)
        self.assertTrue(second.exists())

    def test_legacy_mask_rois_merge_across_roots_and_canonical_wins(self):
        base = ROOT/'data/reference/rgb'/('_legacy_'+self.folder.name)
        first = self.mask_copy(base/'one/masks/ball_02/1/reference.json')
        second = self.mask_copy(base/'deep/two/masks/ball_02/2/reference.json')
        for selected in (self.video.parent, self.collection):
            self.assertEqual(masks.saved_references(self.video, source_root=selected), {'1':first,'2':second})
        self.mask_copy(self.video.parent/'ROI/1/reference.json', x=25)
        with self.assertRaisesRegex(ValueError, 'Conflicting legacy masks'):
            masks.saved_references(self.video, source_root=self.rgb)
        canonical = self.mask_copy(reference_location(self.video, 'masks', roi_id='1'))
        self.assertEqual(masks.saved_references(self.video, source_root=self.rgb), {'1':canonical,'2':second})
        self.assertTrue(first.exists())


if __name__ == '__main__':
    unittest.main()
