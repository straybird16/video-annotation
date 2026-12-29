"""Editing and rendering a point or a box must retain the loaded measurements."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests._fixtures import make_video
from video_annotation.mask_tracking.box_manual_tracks import BoxTrackEdits
from video_annotation.rgb_tracking.manual_tracks import TrackEdits
from video_annotation.rgb_tracking.render import render_tracks
from video_annotation.rgb_tracking.review_versions import review_versions, save_smoothed
from video_annotation.rgb_tracking.tapnextpp import ROOT
from video_annotation.rgb_tracking.track_json import export_tracks_json
from video_annotation.rgb_tracking.video_geometry import DISPLAY_COORDINATE_SPACE


class ReviewVersions(unittest.TestCase):
    def test_points_and_boxes(self):
        for boxes in (False, True):
            with self.subTest(boxes=boxes), tempfile.TemporaryDirectory(dir=ROOT/'data') as tmp:
                folder = Path(tmp)
                video = make_video(folder/'video.mp4', count=23)
                base = folder/'points.csv'
                with base.open("w", newline="") as stream:
                    out = csv.writer(stream)
                    out.writerow(("frame", "point_id", "x", "y", "visible", "quality_score",
                                  "bbox_x", "bbox_y", "bbox_w", "bbox_h"))
                    for f in range(23):
                        cx = 17 + f + (f % 2)
                        out.writerow((f, 8, cx, 26, 1, 1, cx-5, 22, 10, 8))
                meta = dict(kind="rgb_point_tracks", tracker="ostrack" if boxes else "klt-template",
                            point_ids=[8], point_labels=[dict(category="object_center" if boxes else "planar")],
                            query_frame=0, query_frames=[0], query_points_xy=[[17,26]], frames=23,
                            coordinate_space=DISPLAY_COORDINATE_SPACE, display_rotation_degrees=0,
                            source_size_px=[64,48], source_video=video.name, source_metadata_fps=30.)
                if boxes:
                    meta['object_geometry'] = 'axis-aligned box'
                base.with_suffix('.json').write_text(json.dumps(meta))
                if boxes:
                    base = export_tracks_json(base, folder/"tracks.json")
                before = base.read_bytes()
                edits = BoxTrackEdits if boxes else TrackEdits
                model = edits(base)
                for f in (2,8):
                    if boxes:
                        model.set_box_anchor(8, f, [3+f, 5, 8+f, 8])
                    else:
                        model.set_anchor(8, f, 3+f, 8)
                model.set_anchor(8, 9, 22, 17, False)
                model.set_anchor(8, 10, 23, 18)
                plain = model.save(base.parent/"corrected"/base.name)
                smooth = save_smoothed(plain, "version-test")
                children = {'Original':base, 'Interpolated':plain, 'Smoothed':smooth}
                for path in children.values():
                    self.assertEqual(review_versions(edits(path), "corrected/points.csv"),children)
                a, b = edits(plain), edits(smooth)
                self.assertEqual(model.anchors, a.anchors)
                qa = b.metadata["qa_anchor_provenance"]
                self.assertEqual(qa['anchors'], a.opened_metadata['manual_edits']['anchors'])
                if boxes:
                    self.assertEqual(qa['box_anchors'], a.opened_metadata['manual_edits']['box_anchors'])
                    x, v = a.box_preview()
                    y, w = b.box_preview()
                    np.testing.assert_allclose(x[5,0], [8,5,13,8])
                    self.assertTrue((y[w][:,2:] > 0).all())
                    np.testing.assert_allclose(y[w][:,:2]+y[w][:,2:]/2, b.preview()[0][w])
                else:
                    x, v, _ = a.preview()
                    y, w, _ = b.preview()
                    np.testing.assert_allclose(x[5,0], [8,8])
                np.testing.assert_array_equal(v,w)
                self.assertFalse(w[9,0])
                np.testing.assert_array_equal(x[[0,2,8,10]], y[[0,2,8,10]])
                self.assertFalse(np.array_equal(x[12:], y[12:]))
                self.assertEqual(base.read_bytes(), before)
                with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as output:
                    result = render_tracks(smooth, Path(output)/"review.mp4", fps=None,
                                           render_options={"category_videos":False})
                    self.assertEqual(result["tracks"], str(smooth))
                    self.assertEqual((result["frames"],result["fps"]), (23,30))
                a.set_anchor(8,1,8,8)
                a.save()
                self.assertNotIn("Smoothed", review_versions(a,"corrected/points.csv"))
