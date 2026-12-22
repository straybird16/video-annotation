# Stop a track after a sudden jump

Use **Jump guard…** in Review to try a cutoff on saved tracks. It writes a new
file you can inspect without loading a model. For new [OSTrack box runs](OSTRACK.md),
you can also stop inference as soon as a box jumps.

## Choose a limit

The limit measures the change in center velocity in **source pixels per frame²**.
For three consecutive visible frames, the guard compares the Euclidean length
of `c[t] - 2*c[t-1] + c[t-2]` with the limit. Here `c` is the center `(x, y)`.

For example, a center moving horizontally from 100 to 106 to 135 pixels takes
steps of 6 and 29 pixels. The change is 23. With a limit of 20, the track ends
at the second frame. **The third sample and all later samples for that ID are
excluded.** A change of exactly 20 passes. Other IDs continue independently.

Fast, steady motion passes this check. A real turn or camera jolt can trigger it.
Check the source frames around each cutoff and adjust the limit for the source
resolution and frame rate. Changing the preview FPS has no effect.

## Try a cutoff on saved tracks

1. Open **Review → Point tracks** or **Review → Object tracks → Bounding boxes**.
   Load the prediction or correction you want to test and save pending edits.
2. Select **Jump guard…** and enter a positive limit. Clear **Apply to all tracks
   in this file** to check only the selected ID.
3. Choose a new JSON file under `data/` and select **Save proposal and review**.
   Compare the ending with the original video before saving any manual edits.

The same operation works from the workspace root. Replace the example path
with your saved [track file](FORMATS.md).

```bash
run=data/pseudo-ground-truths/point_tracks/demo/clip.mp4/ostrack
video-annotate jump-guard --tracks "$run/tracks.json" --max-acceleration 20
video-annotate render --tracks "$run/corrected-jump/tracks.json" \
  --output outputs/videos/clip-jump-review.mp4
```

- Omit `--point-ids` to check every ID, or add `--point-ids 7 10` to check
  just those two tracks. The proposal keeps unselected tracks intact.
- The default destination is `corrected-jump/tracks.json` beside the input.
  For a second trial, add `--output "$run/trial-30/tracks.json"` and change
  the limit. The command refuses to overwrite an existing file.
- Use a public track collection or a point/box CSV with its JSON sidecar.
  SAM tracks need a collection containing center samples. Native mask folders
  alone have no center samples for this command.

The guard uses saved `x, y` values. A hidden or missing frame restarts the
three-frame check. Retained samples keep their geometry, timestamps and mask
links. A corrected input supplies the already edited positions. Its editable
anchors remain in the input. The proposal records the source path and hash,
selected IDs, limit and cutoffs under `metadata.correction_proposal`, with
`approved` set to `false`.

The [comparison workflow](USAGE.md#compare-saved-tracks) has its own rule for
unreviewed boxes in corrected views. Its fixed limit of 60 is independent of
this proposal and the OSTrack setting below.

## Stop OSTrack during inference

Install the [native source patch](#native-source-patch) once. In **Settings →
Model parameters and motion**, select `ostrack` under **Edit settings for**,
open **Settings…**, set `center_acceleration_limit` and click **Apply**. Run
OSTrack from **Track**. The default `0` disables this inference check.

```bash
video-annotate process --source-dir data/videos/rgb/demo \
  --tracker ostrack --max-acceleration 20
```

The reference box counts as the first sample. OSTrack checks each candidate
before updating its state and stops processing that object at the first excess.
For the example above, the result is `ostrack/guarded-accel20/tracks.json`
under the video's track directory. The ordinary `ostrack/tracks.json` stays
intact. Look in `metadata.inference_jump_guard.cutoffs` for each excluded
frame, measured acceleration and rejected box.

## Native source patch

Only the inference check requires this patch. Use the [pinned OSTrack
checkout](OSTRACK.md#installation) and the [included patch](../patches/ostrack-jump-guard.patch).
From the **Video Annotation source directory**, set `ostrack` to the checkout
path and check the patch before applying it.

```bash
ostrack=/path/to/OSTrack
patch_file="$PWD/patches/ostrack-jump-guard.patch"
git -C "$ostrack" apply --check "$patch_file" && git -C "$ostrack" apply "$patch_file"
```

If the check fails, inspect the checkout revision and any existing edits.
`ACCELERATION_GUARD_VERSION = 1` in `lib/test/tracker/ostrack.py` identifies
the patched version. The worker rejects a positive limit on an unpatched
checkout. The patch leaves the Conda environment unchanged.

[Annotation workflow](USAGE.md) · [Project overview](../README.md)
