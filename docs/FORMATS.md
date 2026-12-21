# Workspace and file contracts

The **Track** view keeps predictions by video and model under
`data/pseudo-ground-truths/point_tracks/<video-key>/`. Point models save
`points.csv` plus metadata. A feature-type subfolder separates overlapping
runs. OSTrack saves `ostrack/tracks.json`, and SAM object runs use
`categorized/<sam-version>/tracks.json`. Corrections are separate by default.

## Unified JSON tracks

The CLI with `--by-category` writes **`categorized/tracks.json`**, one public file for
planar, physical and object-center tracks. `kind` is `rgb_track_collection`, schema1.
Shared source/coordinate/lifetime/provenance metadata lives in `metadata`. Each
entry in `tracks` stores its `point_id`, category, properties, backend and reference
once, plus `columns` and typed `samples` arrays. Samples include source `frame`,
`timestamp_us`, center `x/y`, visibility, score and available pose/full-H values.
Optional missing values are JSON `null`, never NaN. Per-ID lifetimes/gaps are kept.

Reference `point_labels` may also contain optional `preferred_tracker`:
`"klt-template"` or `"tapnextpp"` for planar/physical points; absence/`"auto"`
uses category defaults. Objects use the chosen box model or a saved `"sam"` preference. The
preference stays once per track in public JSON, survives correction/CSV views,
and does not change category, ID, starting frame, patch or mask. `backend` records
the model actually used, independently of semantic category. Legacy
`native/planar` and `native/physical` folder names identify KLT/TAP execution
buckets; their contents can include overrides from either point category.

Timestamps use the source video's presentation timeline in microseconds. If that
timeline is unavailable, nominal source-FPS timing is explicitly flagged as inferred;
these timestamps do not claim an event-camera or monitor playback clock.

Object-center samples have a `mask` cell pointing to a separate native per-frame
NPZ, with its format and native object ID (and ROI ID for SAM2). Masks are not
embedded/repeated in JSON. All dependencies are data-local and relative to the
JSON file. Reference masks describe initial support; sample masks describe actual
per-frame segmentation.

Review/correction, point/pose rendering, pose refinement, named batch rendering
and ready exports accept JSON and retain the format. Existing CSV inputs remain
readable. Legacy algorithms use deterministic disposable CSV views below
`.track-json/`; public correction provenance points to the original JSON, not
that cache. New native point runs and masks stay separate intermediates. Do not
hand-edit or publish compatibility views as authoritative labels.

Export an existing CSV without tracking with
`video-annotate export-json --tracks PATH/points.csv --output PATH/tracks.json`.
Choose a filename other than the CSV's existing `points.json` metadata sidecar.

The configured workspace contains dataset dependencies in `data/` and final
videos/logs in `outputs/`. Dataset metadata may not reference `outputs/`. Model
sources/checkpoints are configured separately with `--models-root` or
`VIDEO_ANNOTATION_MODELS`; they are never part of a dataset export.

Storage uses one fixed **video key**: the exact source path relative to
`data/videos/rgb`, including every directory and the filename extension. For
`data/videos/rgb/my_collection/ball_02/ball_02.mp4`, the key is
`my_collection/ball_02/ball_02.mp4` and references use:

```text
data/reference/rgb/my_collection/ball_02/ball_02.mp4/
  points.csv
  points.json
  points.masks/<content-hash>.png
  masks/<roi_id>/reference.json
  masks/<roi_id>/mask.png
```

Selecting a parent or child source folder changes the queue, never these paths.
Same stems in different folders or extensions remain distinct. Sources elsewhere
under workspace `data/` use `_data/<data-relative-path>` as their key.
Legacy flattened central references, `<video>.points.json`, `ROI/<id>` and
`<video>.rois/<id>` remain readable. Canonical files take precedence; conflicting
legacy histories require explicit migration/review rather than silent overwrite.
Preserved `alternates/`, `legacy/` and `history/` folders are not active references.
New saves use the canonical location above.

Point reference CSV columns are `frame,point_id,x,y,radius,mask`. Coordinates and
radii are native displayed-image pixels; frame indices are zero-based and may
differ between points. Normalized reference dictionaries expose aligned
`point_frames`; the CSV remains authoritative. The JSON sidecar records source
paths, a fixed RGB/data anchor, dimensions and orientation, without duplicating
point rows. Optional masks are
full-frame binary PNGs referenced relative to the CSV. New videos start at ID zero. Existing sparse IDs survive edits. Saved track IDs remain fixed across frames, including visibility gaps.
`video-annotate reindex` migrates older labels across references, predictions,
corrections and point poses together, with adjacent `.pre-reindex` backups and
`id_reindex` provenance. It invalidates old opaque inference/refinement cache
signatures rather than claiming they were recomputed; no model is run.

The point-reference sidecar optionally holds aligned `point_labels`, for example
`[{"category":"planar","properties":["partial_occlusion","shadows"]}]`.
Categories are `planar`, `physical`, `object_center` and legacy/default `unassigned`.
Labels follow CSV row order and stable IDs through frame drafts, deletion and Undo;
the original six CSV columns remain readable. Masked references also store
`bbox_x,bbox_y,bbox_w,bbox_h`, the tight axis-aligned integer XYWH bounds of
all saved foreground pixels, including disconnected components. Manually drawn boxes use the same fields without requiring a mask. Boxes use half-open pixel support; one pixel
has width/height 1. SAM ROI JSON records use the equivalent `bbox_xywh` list.
Boxes are derived without moving the query point or changing its circle/mask. Prediction sidecars preserve the labels.
Categorized exports additionally identify each row's `category` and `backend`;
native per-frame SAM masks remain separate data dependencies. See
[routing and confidence rules](USAGE.md#first-session).

Point predictions mirror RGB folders under
`data/pseudo-ground-truths/point_tracks/<video-key>/<tracker>/`, with a motion
subfolder for non-similarity models. For example,
`.../my_collection/ball_02/ball_02.mp4/klt-template/adaptive/points.csv`.
Files include `points.csv`, its JSON metadata and optional quality diagnostics.
CSV rows identify source `frame`, stable `point_id`, `x`, `y`, `visible` and
`quality_score` (KLT) or `visibility_logit` (TAPNext++). Track metadata stores
aligned `query_frames`; legacy `query_frame` is their minimum. Each point's H
maps from its own query frame, and no CSV row precedes that start. Versioned
lifetime metadata declares each point's retained end; never
assume every ID has a row until video EOF. Use the shared `point_groups` reader
with metadata. Corrected tracks keep source frame IDs and sparse manual-anchor
provenance, without inheriting original pose/fit confidence for corrected rows.

SAM predictions mirror RGB folders under
`data/pseudo-ground-truths/<video-key>/<tracker>/roi_<id>/track/`
(or an explicitly grouped run). Native per-frame mask arrays, metadata and
derived box/circle geometry remain data-local. Grouping computation never merges
object identity. Corrected masks are saved separately beside `track/`.

Overlay videos use the same complete video key under
`outputs/videos/point_tracks/<video-key>/<tracker>/` or
`outputs/videos/rgb_masks/<video-key>/<tracker>/`. Point overlays are `points.mp4`
inside the corresponding optional motion/correction folder; SAM overlays retain
independent ROI names or a combined preview. Overlays use H.264 MP4, YUV420 and faststart.
Rendering may filter visibility/trails, but never changes source coordinates or
timing. Portable GUI session JSON stores settings, not model binaries or tracks.

Point-patch pose refinement saves `refined-<method>/refinement.json` and
`refined-<method>/point_<ID>/pose.csv` plus `pose.json` beside the input point
CSV. Original and corrected inputs therefore have separate default pose folders.
Each row retains absolute source frame, point ID and source-time timestamp;
invalid input gaps/fits are flagged and ended points have no frozen pose tail.
`scale` is fitted similarity scale, distinct from `bbox_scale`; the exported
circle follows the selected query, with radius equal to its saved patch radius
times fitted scale. `rotation_valid` gates arrows/evaluation separately from
center/scale validity. Overlays mirror the source track hierarchy under
`outputs/videos/point_pose/`; dataset metadata does not reference them.

Point-pose refinements additionally retain `pose.raw.csv` before the final gap
sweep. Final `pose.csv` keeps raw `fit_valid`/`rotation_fit_valid` and independently
marks usable `valid`/`rotation_valid`, component interpolation flags and
`pose_source`. Inferred components have no fabricated fit scores. Original/recent
candidate scale/rotation, scores, per-component original weights, disagreement
and recovery flags are included. Interpolation never bridges source-hidden
points or extends their retained lifetimes.

Geometric methods also export `h00..h22`, mapping initialized-reference source
pixels to current source pixels. `homography_valid` identifies measured warps;
interpolation of center/angle/scale never fabricates H. Rotation and
`similarity_scale` summarize the local Jacobian at the query, not a global
homography rotation/zoom. Circle overlays are local summaries. Native candidate
NCC/gain, fallback/reason and solver costs are retained; KLT uses inlier ratios.
The optional `anchored` method alone uses original-biased fusion fields.

## Fit reference boxes

Mask saves automatically include their tight box. **Fit box to mask** in the SAM
and patch editors previews the box without replacing the mask prompt. Backfill
existing saved masks without inference:

```bash
video-annotate fit-boxes --reference-root data/reference/rgb
```

Use `--dry-run` to preview. Changed files are backed up with a summary under
`outputs/runs/reference_boxes_<time>/`; repeated runs are idempotent.
