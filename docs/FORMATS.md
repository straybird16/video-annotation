# Workspace and file formats

To reopen a saved track, choose the prediction or correction named
**`points.csv`** or **`tracks.json`**. Keep the neighboring `points.json` with
each CSV. It holds metadata that the reader needs to identify the video,
interpret coordinates and load masks.

## Find a video's files

The workspace defaults to the directory where you launch `video-annotate`.
Use `--workspace DIR` or `VIDEO_ANNOTATION_WORKSPACE` to select another one.
Relative file arguments still start from the shell's current directory.

A **video key** keeps the source filename, extension and folder structure.
Selecting a different queue or parent folder leaves the key unchanged.

| Source in the workspace | Video key |
| --- | --- |
| `data/videos/rgb/demo/clip.mp4` | `demo/clip.mp4` |
| `data/videos/clip.mp4` | `_data/videos/clip.mp4` |
| `data/videos/demo/clip.mov` | `_data/videos/demo/clip.mov` |

For videos under `data/videos/rgb/`, remove that prefix. For other sources
under `data/`, prefix the data-relative path with `_data/`.

| What you need | Where to look |
| --- | --- |
| Saved references and prompts | `data/reference/rgb/<video-key>/` |
| Point, box and categorized predictions | `data/pseudo-ground-truths/point_tracks/<video-key>/` |
| Native SAM masks for one region | `data/pseudo-ground-truths/<video-key>/<tracker>/roi_<id>/track/` |
| Point and box previews | `outputs/videos/point_tracks/<video-key>/` |
| SAM and pose previews | `outputs/videos/rgb_masks/<video-key>/` and `outputs/videos/point_pose/<video-key>/` |
| [Comparison page](USAGE.md#compare-saved-tracks) | `outputs/videos/point_tracks/comparisons/index.html` |

Keep videos, annotations and every dataset dependency together under `data/`.
Asset paths resolve relative to the file containing them. Previews and run logs
belong in `outputs/`. Dataset JSON cannot depend on them. Configure optional
models separately with `--models-root` or `VIDEO_ANNOTATION_MODELS`.

## References

For `data/videos/rgb/demo/clip.mp4`, the reference folder can contain these files.

```text
data/reference/rgb/demo/clip.mp4/
  points.csv
  points.json
  points.masks/<hash>.png
  masks/<roi_id>/reference.json
  masks/<roi_id>/mask.png
```

The reference CSV holds one starting observation per ID. The first six columns
are required. When any reference has a box, the file includes all four box
columns. Rows without a box leave those cells empty.

```csv
frame,point_id,x,y,radius,mask,bbox_x,bbox_y,bbox_w,bbox_h
0,0,140,85,24,,,,,
12,3,300,160,50,,260,130,80,60
```

| Field | Meaning |
| --- | --- |
| `frame` | Zero-based source frame where this reference starts. Different IDs may start on different frames. |
| `point_id` | Stable, nonnegative ID within the video. New IDs start at zero. Gaps in the numbering are valid. |
| `x`, `y`, `radius` | Center and circle radius in displayed source pixels, after applying video orientation. Zoom and preview size do not affect them. |
| `mask` | Relative path to an optional full-frame binary PNG. The point editor clips saved foreground to the patch circle. |
| `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h` | Top-left position, width and height in source pixels. A box can be drawn directly or fitted to a mask. |

The `rgb_point_reference` sidecar stores source information, dimensions,
orientation and optional `point_labels` in CSV row order. Each label has a
`category` (`planar`, `physical`, `object_center` or `unassigned`), a list of
`properties` and an optional `preferred_tracker`. Automatic routing accepts
`klt-template` or `tapnextpp` for point types and `sam` for object centers.
An omitted preference or `auto` uses the defaults. The track's `backend` tells
you which model ran. See [feature selection and tracking](USAGE.md).

### Fit reference boxes

A mask-derived box encloses every saved foreground pixel, including disconnected
regions. It uses half-open bounds, so a single pixel gives width and height 1.
SAM region metadata stores the same values as `bbox_xywh`.

New mask saves include the box. To backfill older masks, preview the changes
from the workspace root and inspect the report before running the second command.

```bash
video-annotate fit-boxes --reference-root data/reference/rgb --dry-run
video-annotate fit-boxes --reference-root data/reference/rgb
```

The command uses saved masks without loading a model. It preserves centers,
radii, IDs and mask pixels. Check `summary.json` for errors and `backup/` for
previous versions of changed files under `outputs/runs/reference_boxes_<time>/`.

## Predictions and corrections

These examples are relative to `data/pseudo-ground-truths/point_tracks/<video-key>/`.

| Run | Saved track |
| --- | --- |
| KLT-template with adaptive motion | `klt-template/adaptive/points.csv` |
| TAPNext++ | `tapnextpp/points.csv` |
| Online BootsTAPIR | `bootstapir/points.csv` |
| [OSTrack](OSTRACK.md) | `ostrack/tracks.json` |
| SAM objects from **Track** | `categorized/sam31/tracks.json` or `categorized/sam21/tracks.json` |
| CLI `process --by-category` | `categorized/tracks.json` for the selected categories |

Similarity runs omit the motion folder. **Track** can add a feature folder
such as `physical/` before `points.csv` when a model handles a different
feature type or an existing run needs to stay separate. The model folders
under `categorized/native/` hold intermediate results. Use the public
collection to identify categories and backends.

Corrections normally go in `corrected/` beside the prediction and retain the
input format. Manual edits record sparse anchors and their source prediction.
Changed centers or visibility invalidate the old pose and fit on those rows.
Keep the original prediction with its corrections. Replacing it can break the
recorded source links. Native SAM corrections sit beside `track/` and grouped
runs retain separate object IDs.

### Point CSV and sidecar

Prediction rows contain `frame`, `point_id`, `x`, `y`, `visible` and a score
such as `quality_score` or `visibility_logit`. KLT can also save a quality CSV,
pose flags and a three-by-three warp in `warp_h00` through `warp_h22`.
[Pose refinement](POSE_REFINEMENT.md) writes a separate `refined-<method>/`
folder beside the input.

The `rgb_point_tracks` sidecar aligns `query_frames` with `point_ids`.
`query_frame` is the earliest start. Each ID has its own reference frame,
visibility gaps and ending. Read `track_policy` for per-ID ends. A final stored
row can differ from the last visible row. Join samples by **source frame and ID**,
never by row position.

### Unified JSON tracks

`tracks.json` is a schema version 1 `rgb_track_collection`. Shared `metadata`
records the video, coordinates, timing, lifetime policy and provenance. Each
entry of `tracks` stores one `point_id`, label, backend, `reference`, `columns`
and `samples`. Match each sample to **that track's** column list. For example,
this snippet reads the first sample of each nonempty track from an OSTrack run.

```python
from pathlib import Path
from video_annotation.rgb_tracking.track_json import load_tracks_json

run = Path('data/pseudo-ground-truths/point_tracks/demo/clip.mp4/ostrack')
collection = load_tracks_json(run / 'tracks.json')
for track in collection['tracks']:
    if track['samples']:
        row = dict(zip(track['columns'], track['samples'][0]))
        print(track['point_id'], row['frame'], row['x'], row['y'])
```

- Every sample includes `frame`, `timestamp_us`, `x`, `y` and `visible` (0 or 1).
  Frames increase within each ID. Missing optional values use JSON `null`.
- `timestamp_us` follows source presentation time from the first presented
  frame. A fallback to nominal source FPS sets `metadata.timestamps_inferred`
  to `true`. Preview FPS is independent of this clock.
- `reference.patch.mask` identifies initial support when present. A SAM sample's
  `mask` links to a per-frame NPZ by `path`, `format` and native `object_id`,
  plus `roi_id` for SAM2. Keep the referenced assets with the collection.

To export an existing prediction without tracking, choose a fresh filename
under `data/`. Reserve `points.json` for the original CSV sidecar.

```bash
run=data/pseudo-ground-truths/point_tracks/demo/clip.mp4/klt-template/adaptive
video-annotate export-json --tracks "$run/points.csv" --output "$run/tracks.json"
```

Review, rendering and refinement accept the collection directly. Some readers
create disposable CSV copies under `.track-json/`. Edit and share the public
files and their data dependencies.

## Older workspaces

The reader recognizes older reference layouts, including `<video>.points.json`
and `<video>.rois/`. New saves use the stable video key. Resolve conflicts
between old references before saving. Folders named `alternates/`, `legacy/`
and `history/` are excluded from active reference discovery.

Sparse IDs need no cleanup. For legacy CSV sets that require compact IDs,
inspect `video-annotate reindex --dry-run` first. `reindex` creates adjacent
`.pre-reindex` backups and updates recognized references, CSV tracks,
corrections and linked poses. **It skips public `tracks.json` collections
and computes mappings per file.** Avoid it when files use different ID subsets
or a JSON collection must stay aligned. Existing MP4 labels remain unchanged.

[Annotation workflow](USAGE.md) · [Project overview](../README.md)
