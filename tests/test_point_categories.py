"""Reference categories survive source-frame drafts and retain stable query IDs."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from video_annotation.common.source_paths import video_key
from video_annotation.rgb_tracking import annotations
from video_annotation.rgb_tracking.point_categories import (
    category_indices, normalize_point_labels, subset_reference, preferred_tracker,
)
from video_annotation.rgb_tracking.reference_store import reference_signature
from video_annotation.rgb_tracking.tapnextpp import ROOT


class PointCategoryTests(unittest.TestCase):
    def test_preference_is_distinct_from_category_and_survives_subset(self):
        label = dict(category='physical', properties=['tree'], preferred_tracker='klt-template')
        self.assertEqual(normalize_point_labels([label], 1), [label])
        self.assertEqual(preferred_tracker(label), 'klt-template')
        self.assertEqual(preferred_tracker(dict(category='physical')), 'tapnextpp')
        self.assertEqual(preferred_tracker(dict(category='planar', preferred_tracker='tapnextpp')), 'tapnextpp')
        self.assertEqual(preferred_tracker(dict(category='object_center'), 'sam21'), 'sam21')
        self.assertIsNone(preferred_tracker(dict(category='unassigned', preferred_tracker='klt-template')))
        ref = dict(frame=3, points_xy=[[12, 14]], point_labels=[label])
        self.assertEqual(subset_reference(ref, [0])['point_labels'], [label])
        self.assertEqual(normalize_point_labels([dict(category='physical', preferred_tracker='auto')], 1),
                         [dict(category='physical', properties=[])])
        for category, preference in [('physical', 'sam'), ('object_center', 'klt-template'), ('planar', 'missing')]:
            with self.assertRaises(ValueError):
                normalize_point_labels([dict(category=category, preferred_tracker=preference)], 1)

    def test_legacy_normalization_subset_and_properties(self):
        self.assertEqual(normalize_point_labels(None, 1), [{'category': 'unassigned', 'properties': []}])
        self.assertEqual(normalize_point_labels([{'category': 'planar', 'properties': [' shadow ', 'shadow']}], 1),
                         [{'category': 'planar', 'properties': ['shadow']}])
        for labels in ([{'category': 'invalid'}], [{'category': 'planar', 'properties': 'shadow'}], []):
            with self.assertRaises(ValueError):
                normalize_point_labels(labels, 1)
        reference = dict(frame=1, point_frames=[1, 4], point_ids=[3, 9], points_xy=[[2, 3], [7, 8]],
                         patches=[{'radius': 8}, {'radius': 12}],
                         point_labels=[{'category': 'physical'}, {'category': 'object_center'}])
        self.assertEqual(category_indices(reference, 'object_center'), [1])
        selected = subset_reference(reference, [1])
        self.assertEqual((selected['frame'], selected['point_frames'], selected['point_ids']), (4, [4], [9]))
        self.assertEqual(selected['points_xy'], [[7, 8]])
        self.assertEqual(selected['patches'], [{'radius': 12}])
        self.assertEqual(selected['point_labels'], [{'category': 'object_center', 'properties': []}])
        legacy = subset_reference({'frame': 2, 'points_xy': [[2, 3], [7, 8]]}, [1])
        self.assertEqual(legacy['point_ids'], [1])
        self.assertEqual(legacy['point_frames'], [2])

    def test_labels_follow_drafts_delete_undo_save_and_reload(self):
        ROOT.joinpath('data').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'data') as folder:
            video = Path(folder)/'clip.mp4'
            video.touch()
            references = ROOT/'data/reference/rgb'/video_key(video).parent
            self.addCleanup(shutil.rmtree, references, True)
            source = dict(width=96, height=80, number_of_frames=10, fps=30., display_rotation_degrees=0)
            image = np.zeros((80, 96, 3), np.uint8)
            with patch.object(annotations, 'probe_video', return_value=(source, {})):
                controller = annotations.PointController([video], reader=lambda *_: image.copy())
                controller.add([20, 20], label={'category': 'object_center'})
                self.assertEqual(controller.point_labels[0]['category'], 'object_center')
                controller.undo()
                self.assertEqual(controller.points, [])
                self.assertEqual(controller.point_labels, [])
                controller.add([24, 28])
                controller.set_labels([0], {'category': 'planar', 'properties': ['shadow']})
                controller.load_frame(4)
                controller.add([60, 40])
                controller.set_labels([0], {'category': 'physical'})
                controller.add([72, 40])
                controller.set_labels([1], {'category': 'object_center'})
                controller.remove(0)
                self.assertEqual(controller.point_labels[0]['category'], 'object_center')
                controller.undo()
                self.assertEqual([label['category'] for label in controller.point_labels], ['physical', 'object_center'])
                controller.load_frame(0)
                self.assertEqual(controller.point_labels[0]['properties'], ['shadow'])
                saved = controller.save()
                self.assertEqual(saved['point_ids'], [0, 1, 2])
                self.assertEqual(saved['point_frames'], [0, 4, 4])
                path = Path(saved['_reference_path'])
                self.assertEqual(path.read_text().splitlines()[0], 'frame,point_id,x,y,radius,mask')
                self.assertEqual(len(json.loads(path.with_suffix('.json').read_text())['point_labels']), 3)
                before = reference_signature(path, 'points')
                reloaded = annotations.PointController([video], reader=lambda *_: image.copy())
                self.assertEqual(reloaded.point_labels, [{'category': 'planar', 'properties': ['shadow']}])
                reloaded.load_frame(4)
                self.assertEqual([label['category'] for label in reloaded.point_labels], ['physical', 'object_center'])
                reloaded.set_labels([0, 1], {'category': 'planar'})
                reloaded.save()
                self.assertNotEqual(before, reference_signature(path, 'points'))


if __name__ == '__main__':
    unittest.main()
