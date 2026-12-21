# Sudden-jump guard

The installed upstream OSTrack had no jump-stop option. A small local source
patch now checks center acceleration **before accepting a native state update**.
At the first violation that object stops; the offending box is not exported and
later inference for it is skipped. Other objects continue. The first two center
samples establish motion; checking starts with the third.

```bash
video-annotate process \
  --source-dir data/videos/rgb/my_collection --tracker ostrack \
  --max-acceleration 20
```

`20` is an example limit in **source pixels/frame²**, not pixels/frame or seconds.
The rule is `||c[t] - 2*c[t-1] + c[t-2]|| > limit`. Constant velocity is allowed;
legitimate abrupt acceleration can also trigger it. Choose the limit for the
video's motion and frame rate. `0` disables the inference guard (the default).

In the GUI choose **ostrack → Settings → center_acceleration_limit**. This is
saved with session settings; no extra permanent toolbar is needed. Guarded runs
use `ostrack/guarded-accel20/tracks.json` and corresponding video/log folders,
preserving ordinary `ostrack/tracks.json`. Native cutoff frames and rejected boxes
are recorded. Review loads the variant selected by the current OSTrack setting.

## Existing point or object tracks

Create a separate correction proposal without rerunning any model:

```bash
video-annotate jump-guard \
  --tracks data/path/tracks.json --max-acceleration 20 \
  --output data/path/corrected-jump/tracks.json
```

JSON point/box/mask-center collections and legacy point/box CSV+metadata are
accepted. Add `--point-ids 7 10` to limit the proposal to selected tracks. By
default all IDs are checked, and output is `corrected-jump/tracks.json` beside
the input. Existing input or destination files are never overwritten.

In **Review → Point tracks** or **Review → Object tracks → Bounding boxes**, press
**Jump guard…**. A small dialog sets the limit, selected/all IDs and destination;
**Save proposal and review** opens the result. Save current edits first. Native
SAM mask folders must first be represented as a public track collection; the
guard does not load SAM or alter mask pixels.

The filter checks three consecutive **visible** source frames, never across
visibility gaps, absent samples or query starts. It removes the offending sample
and all later samples of that ID. Retained centers, H/poses, boxes, timestamps
and mask references stay unchanged. A corrected input's existing estimates
become the proposal baseline; exact input provenance remains linked by hash,
and its original editable anchors remain in the input file. The proposal is not
marked human-approved or automatically applied to the current prediction queue.

Render a proposal directly using `video-annotate render --tracks ...
--output outputs/path/proposal.mp4`, or use review's rendering button. No active
batch is restarted or filtered automatically by enabling this feature.

## Native source patch

For an unpatched OSTrack checkout,
apply `patches/ostrack-jump-guard.patch` from this tool to the documented pinned
OSTrack source before enabling the inference guard. This native-only patch is
independent of its conda environment YAML. Check before applying; do not apply it
twice. An unpatched model checkout produces a clear error when the limit is enabled.

```bash
git -C /path/to/OSTrack apply --check /path/to/video-annotation/patches/ostrack-jump-guard.patch
git -C /path/to/OSTrack apply /path/to/video-annotation/patches/ostrack-jump-guard.patch
```
