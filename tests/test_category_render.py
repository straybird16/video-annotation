"""Category exports preserve identities/styles while decoding the source once."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from video_annotation.rgb_tracking import render
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.track_pose import WARP_FIELDS
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE
from video_annotation.common.video import h264_encoding_args


def fixture(folder):
    folder = Path(folder);video = folder/'source.mp4';video.write_bytes(b'fixture')
    tracks = folder/'points.csv'
    ids = [7, 11, 17];queries = [[25., 68.], [65., 68.], [100., 68.]]
    fields = ['frame','point_id','x','y','visible','quality_score','pose_valid','rotation_valid','scale',
              'bbox_x','bbox_y','bbox_w','bbox_h',*WARP_FIELDS]
    with tracks.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fields);writer.writeheader()
        for frame in range(3):
            for identity, xy in zip(ids,queries):
                row = dict(frame=frame,point_id=identity,x=xy[0],y=xy[1],visible=1,
                           quality_score=1,pose_valid=1,rotation_valid=1,scale=1.)
                row.update(zip(WARP_FIELDS,np.eye(3).ravel()))
                if identity==17:row.update(bbox_x=90,bbox_y=55,bbox_w=20,bbox_h=26)
                writer.writerow(row)
    metadata = dict(kind='rgb_point_tracks',tracker='categorized',coordinate_space=DISPLAY_COORDINATE_SPACE,
        source_video='source.mp4',source_size_px=[128,96],source_metadata_fps=30.,display_rotation_degrees=0,
        source_file_stat=[video.stat().st_size,video.stat().st_mtime_ns],query_frame=0,frames=3,point_ids=ids,
        query_points_xy=queries,query_patches=[dict(radius=9) for _ in ids],
        point_labels=[dict(category=category,properties=[]) for category in ('planar','physical','object_center')])
    tracks.with_suffix('.json').write_text(json.dumps(metadata));return tracks


class CategoryRenderTests(unittest.TestCase):
    def test_four_views_one_decode_and_category_specific_geometry(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'data') as data, tempfile.TemporaryDirectory(dir=ROOT/'outputs') as out:
            tracks=fixture(data);target=Path(out)/'points.mp4';images={};settings={}
            class Writer:
                def __init__(self,path,size,fps,**options):
                    self.name=next(name for name in ('planar','physical','objects') if f'.{name}.' in Path(path).name) if any(f'.{name}.' in Path(path).name for name in ('planar','physical','objects')) else 'combined'
                    Path(path).write_bytes(b'preview');images[self.name]=[];settings[self.name]=(size,fps,options)
                def write(self,image):images[self.name].append(image.copy())
                def close(self):pass
            source=dict(width=128,height=96,fps=30.,number_of_frames=3,display_rotation_degrees=0)
            from video_annotation.pose.overlay import draw_point_pose_rows
            with patch.object(render,'probe_video',return_value=(source,{})), \
                 patch.object(render,'video_frames',side_effect=lambda *a,**k:iter(np.full((3,96,128,3),60,np.uint8))) as decode, \
                 patch.object(render,'H264Writer',Writer), \
                 patch('video_annotation.pose.overlay.draw_point_pose_rows',wraps=draw_point_pose_rows) as draw:
                result=render.render_tracks(tracks,target,max_width=32)
                self.assertEqual(decode.call_count,1)
                self.assertEqual(set(result['views']),set(render.CATEGORY_VIEWS))
                self.assertTrue(all(len(frames)==3 for frames in images.values()))
                for size,fps,options in settings.values():
                    self.assertEqual(size,(128,96));self.assertEqual(fps,120.)
                    self.assertEqual(options,dict(crf=18,preset='ultrafast',fast_decode=True))
                self.assertTrue(all(set(call.args[1]) <= {7} for call in draw.call_args_list))
                self.assertTrue(any(set(call.args[1]) == {7} for call in draw.call_args_list))
                # Object output draws its measured bbox but no center point/pose.
                self.assertTrue(np.any(images['objects'][0][65:72,90] != 60))
                np.testing.assert_array_equal(images['objects'][0][68,100],[60,60,60])
                # A two-pixel physical point has no radius-nine template outline.
                self.assertTrue(np.any(images['physical'][0][68,65] != 60))
                np.testing.assert_array_equal(images['physical'][0][76:79,63:66],np.full((3,3,3),60,np.uint8))
                result=render.render_tracks(tracks,target,max_width=32)
                self.assertTrue(result['reused']);self.assertEqual(decode.call_count,1)
                Path(result['views']['physical']['output']).unlink()
                result=render.render_tracks(tracks,target,max_width=32)
                self.assertFalse(result['reused']);self.assertEqual(decode.call_count,2)

    def test_combined_only_switch_and_explicit_resize(self):
        from video_annotation.rgb_tracking.render_options import normalize_render_options
        options=normalize_render_options(dict(category_videos=False,source_resolution=False))
        self.assertEqual(render._view_paths(Path('points.mp4'),True,options),{'combined':Path('points.mp4')})
        for bad in ({'category_videos':1},{'fast_decode':'true'},{'physical_point_alpha':0},
                    {'object_alpha':float('nan')},{'physical_point_radius':0},{'object_line_width':True}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):normalize_render_options(bad)

    def test_fast_decode_is_encoder_tuning_not_a_loss_of_frame_identity(self):
        ordinary=h264_encoding_args(crf=18,preset='ultrafast')
        tuned=h264_encoding_args(crf=18,preset='ultrafast',fast_decode=True)
        self.assertNotIn('-tune',ordinary)
        self.assertEqual(tuned[tuned.index('-tune')+1],'fastdecode')
        self.assertEqual(tuned[tuned.index('-crf')+1],'18')

if __name__=='__main__':unittest.main()
