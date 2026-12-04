import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from video_annotation.rgb_tracking.comparison_sources import discover, source_csvs


class ComparisonSourcesTest(unittest.TestCase):
    def test_physical_edit_and_deletion_preserve_planar_and_require_the_original_pass(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            key = Path('set/clip.mp4')
            video = workspace/'data/videos/rgb'/key
            video.parent.mkdir(parents=True)
            video.touch()
            root = workspace/'data/pseudo-ground-truths/point_tracks'/key/'categorized/native'

            def write(folder, ids, category, **extra):
                path = folder/'points.csv'
                folder.mkdir(parents=True)
                path.write_text('frame,point_id,x,y,visible,quality_score\n' +
                                ''.join(f'0,{i},1,1,1,1.0\n' for i in ids))
                path.with_suffix('.json').write_text(json.dumps(dict(
                    source_video=os.path.relpath(video, folder), point_ids=ids,
                    point_labels=[dict(category=category) for _ in ids], query_frame=0, frames=1, **extra)))
                return path

            planar = write(root/'planar', [3], 'planar')
            physical = write(root/'physical', [7, 8], 'physical')
            corrected = write(root/'physical/corrected/agent', [7], 'physical', manual_edits=dict(
                base_tracks='../../points.csv', base_tracks_sha256=hashlib.sha256(physical.read_bytes()).hexdigest(),
                deleted_point_ids=[8]))
            versions = discover(video, workspace)
            original = {p:ids for p, _, ids in source_csvs(versions['original'])}
            edited = {p:ids for p, _, ids in source_csvs(versions['corrected/agent'])}
            self.assertEqual(original, {planar:{3:'planar'}, physical:{7:'physical', 8:'physical'}})
            self.assertEqual(edited, {planar:{3:'planar'}, corrected:{7:'physical'}})
            physical.write_text(physical.read_text().replace('1.0', '2.25'))
            self.assertEqual(list(discover(video, workspace)), ['original'])
