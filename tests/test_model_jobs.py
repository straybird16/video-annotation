"""Read-only selection, overwrite consent and a tiny CPU-only tracking pass."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests._fixtures import make_video
from video_annotation.rgb_tracking.annotations import save_reference
from video_annotation.rgb_tracking.category_tracking import CategoryProcessor
from video_annotation.rgb_tracking.comparison_sources import discover, source_csvs
from video_annotation.rgb_tracking.model_jobs import plan_tracking, run_tracking
from video_annotation.rgb_tracking.workflow import Cancelled, Processor


class ModelJobTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        for module in ('tapnextpp', 'reference_store', 'workflow', 'category_tracking', 'ostrack'):
            stack.enter_context(patch(f'video_annotation.rgb_tracking.{module}.ROOT', self.root))
        self.video = make_video(self.root/'data/videos/clip.mp4', count=5)
        save_reference(self.video, 0, [[24, 18], [26, 20], [23, 19], [25, 19]], 64, 48,
                       point_frames=[0, 1, 3, 2], point_ids=[2, 6, 7, 14],
                       point_labels=[dict(category='planar'), dict(category='physical'),
                                     dict(category='object_center'),
                                     dict(category='physical', preferred_tracker='klt-template')],
                       patches=[dict(radius=10), dict(radius=10),
                                dict(radius=12, bbox_xywh=[17, 11, 12, 16]), dict(radius=10)])
        self.processor = Processor(backend='klt')

    def test_auto_preflight_and_box_filter(self):
        route = CategoryProcessor(self.processor)
        plan = plan_tracking(route, [self.video], ['planar', 'physical', 'object_center'])
        self.assertFalse((self.root/'data/pseudo-ground-truths').exists())
        self.assertFalse(plan.conflicts)
        self.assertEqual([(j.backend, j.reference['point_ids'], j.reference['frame']) for j in plan.jobs],
                         [('klt-template', [2], 0), ('klt-template', [14], 2),
                          ('ostrack', [7], 3), ('tapnextpp', [6], 1)])
        from video_annotation.rgb_tracking.ostrack import collect_queries
        _, queries, _ = collect_queries(self.video, plan.jobs[2].reference)
        self.assertEqual(queries[0]['bbox_xywh'], [17, 11, 12, 16])
        self.assertEqual(queries[0]['point_id'], 7)

    def test_auto_respects_saved_sam_preference_unless_overridden(self):
        from video_annotation.rgb_tracking.model_jobs import _routes
        ref = {'point_labels': [dict(category='object_center', properties=[], preferred_tracker='sam')],
               'patches': [dict(bbox_xywh=[1, 2, 10, 12])]}
        self.assertEqual(_routes(ref, ['object_center'], None, 'ostrack', 'sam21'),
                         {('sam21', 'object_center'): [0]})
        self.assertEqual(_routes(ref, ['object_center'], 'ostrack', 'ostrack'),
                         {('ostrack', 'object_center'): [0]})

    def test_explicit_sam_uses_object_only_collection(self):
        from tests.test_category_tracking import FakeMasks
        route = CategoryProcessor(Processor(source_root=self.video.parent), mask_processor_factory=FakeMasks)
        plan = plan_tracking(route, [self.video], ['object_center'], object_backend='sam31')
        with patch.object(FakeMasks, 'events', [], create=True):
            result = run_tracking(route, plan)
        self.assertFalse(result['errors'])
        self.assertEqual(result['results'][0]['point_ids'], [7])
        self.assertEqual(plan.jobs[0].tracks.parent.name, 'sam31')
        self.assertFalse(route.paths_for(self.video)['tracks'].exists())

    def test_only_selected_types_are_replaced_and_discovered(self):
        jobs = {}
        for category in ('planar', 'physical'):
            plan = plan_tracking(self.processor, [self.video], [category])
            self.assertFalse(plan.conflicts)
            self.assertFalse(run_tracking(self.processor, plan)['errors'])
            jobs[category] = plan.jobs[0].tracks
        sources = source_csvs(discover(self.video, self.root)['original'])
        self.assertEqual({path: ids for path, _, ids in sources},
                         {jobs['planar']: {2: 'planar'}, jobs['physical']: {6: 'physical', 14: 'physical'}})
        self.assertEqual(json.loads(jobs['physical'].with_suffix('.json').read_text())['query_frames'], [1, 2])
        plan = plan_tracking(self.processor, [self.video], ['physical'])
        self.assertIn(jobs['physical'], plan.conflicts)
        self.assertNotIn(jobs['planar'], plan.conflicts)
        old = jobs['physical'].read_bytes()
        with self.assertRaises(FileExistsError):
            run_tracking(self.processor, plan)
        with self.assertRaises(Cancelled):
            run_tracking(self.processor, plan, overwrite=True, cancel=lambda: True)
        self.assertEqual(jobs['physical'].read_bytes(), old)
        jobs['physical'].touch()
        with self.assertRaises(FileExistsError):
            run_tracking(self.processor, plan, overwrite=True)
