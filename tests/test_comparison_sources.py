import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from video_annotation.rgb_tracking.comparison_sources import LATEST, LATEST_SMOOTH, discover, source_csvs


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

    def test_paired_save_preserves_earlier_edits_to_untouched_tracks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/'data/videos/rgb/test.mp4'
            video.parent.mkdir(parents=True)
            video.touch()
            folder = root/'data/pseudo-ground-truths/point_tracks/test.mp4/bootstapir'

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            def write(parent, **fields):
                parent.mkdir(parents=True)
                path = parent/'points.csv'
                path.write_text('frame,point_id,x,y,visible\n0,1,2,3,1\n0,2,4,5,1\n')
                path.with_suffix('.json').write_text(json.dumps(dict(
                    source_video=os.path.relpath(video, parent), point_ids=[1, 2],
                    query_frame=0, frames=1, model_category='physical', **fields)))
                return path

            base = write(folder)
            for i in (1, 2):
                plain = write(folder/'corrected'/str(i), manual_edits=dict(
                    base_tracks='../../points.csv', base_tracks_sha256=digest(base),
                    anchors={str(i): [dict(frame=0, visible=True)]}))
                os.utime(plain, (i*100, i*100))
                smooth = write(plain.parent/'smoothed', review_version='smoothed',
                               trajectory_smoothing=dict(window_frames=7),
                               pose_provenance=dict(source_tracks='../points.csv',
                                   source_tracks_sha256=digest(plain),
                                   source_metadata_sha256=digest(plain.with_suffix('.json'))))
            versions = discover(video, root)
            for name in (LATEST, LATEST_SMOOTH):
                expected = {folder/'corrected'/str(i)/('smoothed' if name == LATEST_SMOOTH else '')/'points.csv': (i,)
                            for i in (1, 2)}
                self.assertEqual({edit.path: edit.point_ids for edit in versions[name].edits}, expected)
            # Metadata can change without any movement, e.g. edited visibility notes.
            side = plain.with_suffix('.json')
            side.write_text(side.read_text() + '\n')
            self.assertNotIn(smooth, discover(video, root)[LATEST_SMOOTH].input_paths)

    def test_newer_box_sibling_only_replaces_edited_ids_and_keeps_deletion(self):
        with TemporaryDirectory() as tmp, patch('video_annotation.rgb_tracking.tapnextpp.ROOT', Path(tmp)):
            root = Path(tmp)
            key = Path('set/clip.mp4')
            video = root/'data/videos/rgb'/key
            video.parent.mkdir(parents=True)
            video.touch()
            folder = root/'data/pseudo-ground-truths/point_tracks'/key/'ostrack'
            def save(parent, records, **fields):
                parent.mkdir(parents=True,exist_ok=True)
                path = parent/'tracks.json'
                metadata = dict(kind='rgb_point_tracks',tracker='ostrack',source_size_px=[32,32],
                                source_video=os.path.relpath(video,parent), query_frame=0,frames=1,
                                reference_ids=[dict(point_id=i,reference_id=str(i)) for i in records],**fields)
                tracks = [dict(point_id=i,category='object_center',backend='ostrack',properties=[],
                               reference=dict(frame=0,point_xy=[4,4],patch={}),
                               columns=['frame','timestamp_us','x','y','visible','bbox_x','bbox_y','bbox_w','bbox_h'],
                               samples=[[0,0,4,4,1,2,2,4,4]]) for i in records]
                path.write_text(json.dumps(dict(schema_version=1,kind='rgb_track_collection',
                                                metadata=metadata,tracks=tracks)))
                return path
            ids = [0,1,2,3]
            base = save(folder,ids)
            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            guard = save(folder/'guarded',ids,correction_proposal=dict(kind='acceleration_jump_guard',
                         source_tracks='../tracks.json',source_tracks_sha256=digest(base)))
            a = save(folder/'guarded/a',ids,manual_edits=dict(base_tracks='../tracks.json',
                     base_tracks_sha256=digest(guard),anchors={'0':[dict(frame=0,visible=True)]}))
            b = save(folder/'b',[0,1,3],manual_edits=dict(base_tracks='../tracks.json',base_tracks_sha256=digest(base),
                     box_anchors={'1':{'0':[2,2,4,4]}},deleted_point_ids=[2]))
            os.utime(a,(100,100))
            os.utime(b,(200,200))
            versions = discover(video,root)
            edits = {e.path:(e.point_ids,e.deleted_ids) for e in versions[LATEST].edits}
            self.assertEqual(edits,{a:((0,),()),b:((1,),(2,))})
            for key in (LATEST,LATEST_SMOOTH):
                groups = list(source_csvs(versions[key]))
                visible = {i:m['comparison_bbox_policy'] for _,m,labels in groups for i in labels}
                self.assertEqual(set(visible),{0,1,3})
                self.assertFalse(visible[0]['guard'])
                self.assertFalse(visible[1]['guard'])
                self.assertEqual(visible[1]['pinned_frames']['1'],[0])
                self.assertTrue(visible[3]['guard'])
                self.assertEqual(visible[3]['smooth'],key==LATEST_SMOOTH)

    def test_mask_review_uses_dataset_id_and_saved_smoothing(self):
        from video_annotation.common.saved_masks import export_saved_tracks
        from video_annotation.mask_tracking.manual_tracks import MaskTrackEdits
        from tests._fixtures import make_video
        import numpy as np
        with TemporaryDirectory() as tmp, patch('video_annotation.rgb_tracking.tapnextpp.ROOT',Path(tmp)):
            root = Path(tmp)
            video = root/'data/videos/rgb/set/clip.mp4'
            key = video.relative_to(root/'data/videos/rgb')
            video.parent.mkdir(parents=True)
            make_video(video,width=48,height=32,count=3)
            folder = root/'data/pseudo-ground-truths'/key/'sam31/roi_point_7/track'
            folder.mkdir(parents=True)
            mask = np.zeros((32,48),bool)
            mask[5:10,5:10] = True
            for frame in range(3):
                np.savez_compressed(folder/f'{frame:06d}.npz',frame_index=frame,out_obj_ids=np.array([8]),
                                    out_binary_masks=mask[None],out_probs=np.array([0.9],np.float32))
            (folder/'metadata.json').write_text(json.dumps(dict(kind='rgb_mask_tracks',
                native_format='sam3',source=os.path.relpath(video,folder),frames=[0,1,2],
                image_size=[48,32],object_ids=[8],roi_id='point_7',reference_frame=0,
                input_signature='fixture',source_file_stat=[video.stat().st_size,video.stat().st_mtime_ns])))
            export_saved_tracks(folder,format='sam3',video=video)
            editor = MaskTrackEdits(folder)
            editor.set_anchor(8,1,np.roll(mask,3,axis=1))
            saved = editor.save_versions(folder.with_name('review'))
            versions = discover(video,root)
            for key,name in ((LATEST,'interpolated'),(LATEST_SMOOTH,'smoothed')):
                render_path, meta, labels = next(source_csvs(versions[key]))
                self.assertEqual(render_path,saved[name]/'geometry/track_8.csv')
                self.assertEqual(labels,{7:'object_center'})
                self.assertEqual(meta['comparison_bbox_policy'],dict(guard=False,smooth=False,pinned_frames={'7':[1]}))
