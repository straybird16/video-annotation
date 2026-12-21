"""Fixed source identities across folder selection and saved render workflows."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from video_annotation.mask_tracking import render as mask_render
from video_annotation.mask_tracking import workflow as masks
from video_annotation.rgb_tracking import tapnextpp
from video_annotation.rgb_tracking import publication
from video_annotation.rgb_tracking import workflow as points


class CanonicalArtifactPathsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rgb = self.root / 'data/videos/rgb'
        self.video = self.rgb / 'collection/clip/clip.mp4'
        self.video.parent.mkdir(parents=True)
        self.video.touch()
        self.stack = self.enterContext(ExitStack())
        for module in (tapnextpp, points, masks, publication):
            self.stack.enter_context(patch.object(module, 'ROOT', self.root))

    def test_exact_key_keeps_every_directory_and_extension(self):
        key = Path('collection/clip/clip.mp4')
        point_paths = points.artifact_paths(self.video, 'klt-template', motion_model='adaptive')
        self.assertEqual(point_paths['tracks'], self.root / 'data/pseudo-ground-truths/point_tracks' /
                         key / 'klt-template/adaptive/points.csv')
        self.assertEqual(point_paths['overlay'], self.root / 'outputs/videos/point_tracks' /
                         key / 'klt-template/adaptive/points.mp4')
        self.assertEqual(point_paths['profile'], self.root / 'outputs/runs/point_tracks' /
                         key / 'klt-template/adaptive/profile.json')
        mask_paths = masks.artifact_paths(self.video, 'sam31', '2')
        self.assertEqual(mask_paths['tracks'], self.root / 'data/pseudo-ground-truths' /
                         key / 'sam31/roi_2/track')
        self.assertEqual(mask_paths['overlay'], self.root / 'outputs/videos/rgb_masks' /
                         key / 'sam31/roi_2.mp4')

    def test_same_stems_in_different_directories_or_formats_remain_distinct(self):
        videos = [self.video, self.video.with_suffix('.mov'), self.rgb / 'other/clip/clip.mp4']
        for builder in (points.artifact_paths, lambda video: masks.artifact_paths(video, 'sam21')):
            paths = [builder(video)['tracks'] for video in videos]
            self.assertEqual(len(set(paths)), len(videos))
            for video, target in zip(videos, paths):
                self.assertIn(video.name, target.parts)

    def test_sources_elsewhere_under_data_use_data_namespace(self):
        video = self.root / 'data/external/clip.mp4'
        key = Path('_data/external/clip.mp4')
        self.assertEqual(points.artifact_paths(video)['tracks'],
                         self.root / 'data/pseudo-ground-truths/point_tracks' / key / 'tapnextpp/points.csv')
        self.assertEqual(masks.artifact_paths(video, 'sam21')['tracks'],
                         self.root / 'data/pseudo-ground-truths' / key / 'sam21/roi_1/track')

    def test_point_render_queue_uses_same_paths_for_parent_and_child_selection(self):
        parent, child = self.rgb / 'collection', self.video.parent
        paths = points.artifact_paths(self.video, 'klt-template')
        corrected = paths['tracks'].parent / 'review/final.csv'
        corrected.parent.mkdir(parents=True)
        corrected.touch()
        corrected.with_suffix('.json').write_text(json.dumps({
            'kind': 'rgb_point_tracks', 'manual_edits': {'source': 'fixture'}}))
        with patch('video_annotation.rgb_tracking.render.render_tracks',
                   return_value={'output': 'fixture'}) as render:
            for selection in (parent, child):
                processor = points.Processor(backend='klt-template', source_root=selection,
                                             backend_options={'motion_model': 'similarity'})
                self.assertEqual(processor.paths_for(self.video), paths)
                result = processor.process_all([self.video], mode='render', corrected_name='review/final.csv')
                self.assertEqual(len(result['results']), 1)
                self.assertIsNone(processor.tracker)
        for call in render.call_args_list:
            self.assertEqual(call.args[0], corrected)
            self.assertEqual(call.args[1], paths['overlay'].parent / 'review/final.mp4')

    def test_sam_folder_render_preserves_key_for_parent_and_child_selection(self):
        paths = masks.artifact_paths(self.video, 'sam31')
        paths['tracks'].mkdir(parents=True)
        (paths['tracks'] / 'metadata.json').write_text(json.dumps({
            'source': os.path.relpath(self.video, paths['tracks'])}))
        expected = paths['overlay'].with_name('all_rois.mp4')
        with patch.object(mask_render, 'render_masks', return_value={'output': 'fixture'}) as render:
            for selection in (self.rgb / 'collection', self.video.parent):
                result = mask_render.render_folder(selection)
                self.assertEqual(len(result), 1)
                self.assertEqual(render.call_args.args, ([paths['tracks']], expected))

    def test_named_render_keeps_key_under_nested_master_and_explicit_output_root(self):
        paths = points.artifact_paths(self.video, 'klt-template', motion_model='adaptive')
        corrected = paths['tracks'].parent / 'review/final.csv'
        corrected.parent.mkdir(parents=True)
        corrected.touch()
        corrected.with_suffix('.json').write_text(json.dumps({
            'kind': 'rgb_point_tracks', 'manual_edits': {'source': 'fixture'}}))
        root = self.root / 'data/pseudo-ground-truths/point_tracks'
        default_output = self.root / 'outputs/videos/point_tracks'
        custom_output = self.root / 'outputs/videos/chosen'
        with patch('video_annotation.rgb_tracking.render.render_tracks',
                   return_value={'output': 'fixture'}) as render:
            for master in (root, root / 'collection', paths['tracks'].parent):
                for destination in (None, custom_output):
                    result = publication.render_named_tracks(master, 'review/final.csv', destination)
                    self.assertEqual(result['tracks'], 1)
                    expected = (destination or default_output) / corrected.relative_to(root).with_suffix('.mp4')
                    self.assertEqual(render.call_args.args, (corrected, expected))

    def test_named_render_retains_arbitrary_imported_master_layout(self):
        master = self.root / 'data/imported'
        corrected = master / 'experiment/review/final.csv'
        corrected.parent.mkdir(parents=True)
        corrected.touch()
        corrected.with_suffix('.json').write_text(json.dumps({
            'kind': 'rgb_point_tracks', 'manual_edits': {'source': 'fixture'}}))
        with patch('video_annotation.rgb_tracking.render.render_tracks',
                   return_value={'output': 'fixture'}) as render:
            publication.render_named_tracks(master, 'review/final.csv')
        self.assertEqual(render.call_args.args, (corrected,
            self.root / 'outputs/videos/point_tracks/experiment/review/final.mp4'))


if __name__ == '__main__':
    unittest.main()
