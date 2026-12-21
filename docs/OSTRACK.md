# OSTrack boxes and object review

An optional native acceleration guard stops jumped objects before state updates;
existing point/box tracks also support separate correction proposals. See
[Jump guard](JUMP_GUARD.md) for CLI/GUI controls and source patch installation.

## Installation

The box adapter uses a separate Conda environment named `ostrack`.
Install [OSTrack](https://github.com/botaoye/OSTrack/tree/33b5e12586216b7fd0e95d255bd01ba44cbec759)
in `<models-root>/OSTrack` using the upstream setup instructions. Configure
the upstream test environment and its `save_dir`. The default parameters
are `vitb_384_mae_ce_32x4_ep300`. Place the matching model under
`<save_dir>/checkpoints/train/ostrack/vitb_384_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar`.
Use the optional [guard patch](JUMP_GUARD.md#native-source-patch) only if you
want the native acceleration limit. Launch the GUI in `video-annotation`.

## Tracking

Track saved box/mask references from the workspace root.

```bash
conda activate video-annotation
video-annotate process --source-dir data/videos/rgb/my_collection --tracker ostrack
```

Add `--overlay --overlay-fps 120` for a portable box overlay. To render saved
tracks without inference, use the same command with `--render-only`; saved
`corrected/tracks.json` is preferred. The explicit OSTrack selection bypasses
category routing and processes every saved box/mask prompt, skipping points
without either. Reference starting frames and point IDs are preserved.

The adapter activates the separate named **ostrack** conda environment in a child
process. Install the upstream checkout/checkpoint under the configured models
root. In the main GUI choose **Track → Model → ostrack**; its settings expose `repo`,
`parameters`, `conda_env`, `conda_executable` and CPU `threads` (default 1).
Use `--tracker-options options.json` for the same CLI options. SAM annotation also
has **Track boxes: OSTrack** and **OSTrack queued / all** buttons; save drafts
first. SAM inference is not required when a reference box or saved mask exists.

A missing box is computed as the tight axis-aligned **XYWH** rectangle of the
saved mask. One network is shared across independent native object states, and
each video is decoded once. Tracking starts each object at its own reference
frame and runs forward. Native OSTrack does not provide calibrated visibility
or confidence here: a finite predicted box is not proof the object is visible.
Use review anchors to mark occlusions/endings.

## Files and merging

- References: `data/reference/rgb/<video-key>/points.csv` plus metadata/masks;
  saved SAM ROI references are also discovered.
- Prediction: `data/pseudo-ground-truths/point_tracks/<video-key>/ostrack/tracks.json`.
- Corrections: `ostrack/corrected/tracks.json`, keeping originals unchanged.
- Overlay: `outputs/videos/point_tracks/<video-key>/ostrack/boxes.mp4`.
- Worker log/profile: `outputs/runs/point_tracks/<video-key>/ostrack/`.

`<video-key>` is the exact path relative to `data/videos/rgb`, including the
filename extension; opening a parent or child folder does not change storage.
The public JSON stores per-track metadata and timestamped box samples, with
reference-mask assets kept separately. It does not depend on temporary CSV/text.

The annotation workflow merges native per-object text files automatically. It
checks IDs, starts, exact frame coverage, boxes and unchanged input hashes,
verifies JSON against every native box, then deletes only the listed text parts.
Failed merges retain inputs. Completed matching runs are reused; `--force`
archives a prior result before rebuilding. A retained job can be merged manually:

```bash
video-annotate merge-boxes --manifest data/path/.ostrack-SIGNATURE/job.json
# Add --keep-parts to retain verified native text files.
```

## Review object track

The combined GUI tab **Review → Object tracks** contains **Bounding boxes**
and **Masks / SAM** views. Load the current video's boxes or browse `tracks.json`.
Normal dragging moves a box; **Draw / resize box by dragging** replaces its
extent. Numeric XYWH and **Set box** provide exact edits. Releasing outside
the image clips the endpoint; changing source frame cancels the gesture. Amber
shows the correction and dashed cyan preserves the original comparison.

Box review reuses point review's frame navigation, zoom/pan, trails, tune interval,
visible/occluded anchors, multiple-anchor deletion, whole-track deletion, undo,
tail stop/keep/reconnect, save-as/named corrections, rendering and ready export.
Box centers and dimensions interpolate between visible manual anchors; explicit
hidden boundaries remain hidden. A final occluded **Stop** anchor excludes that
frame and all later samples while keeping preceding data. Shortcuts include
Left/Right for label steps, comma/period for one frame, Ctrl+S to save, Ctrl+Z to
undo, and Delete/Backspace for selected anchors. Native SAM mask review remains
in the second view.
