# Command-line recipes

Activate `video-annotation` and run these commands from your workspace root.
Replace `demo` and `clip.mp4` with your folder and filename. If you've already
tracked the video, [render a saved track](#render-a-saved-track) or
[compare versions](#compare-versions) without loading a model.

## Run one model on a folder

[Save references](USAGE.md#first-session) first. This CPU example uses KLT
with adaptive motion for **every saved point** in the folder and writes a
preview. Videos without saved point references are skipped.

```bash
video-annotate process --source-dir data/videos/rgb/demo --no-recursive \
  --no-by-category --tracker klt-template --motion-model adaptive --overlay
```

Remove `--no-recursive` to include subfolders. `--config session.json` can
supply settings such as the source folder and tracker. Explicit flags override
those settings. **The saved Track scope and queue apply only in the GUI.**
`process` scans the source folder even if you saved **Current video** or
**Queue**. To reopen that selection, use `video-annotate annotate --config session.json`.

Existing predictions stop a tracking run unless you pass `--force`. Replacing
a prediction can invalidate [saved corrections](REVIEW.md). Keep the original
and its linked edits together when you need to preserve a reviewed version.

To follow only physical landmarks with
[Online BootsTAPIR](OPTIONAL_MODELS.md#online-bootstapir), use the model directly.
It skips other feature types and keeps the saved starting frame of each point.

```bash
video-annotate process --source-dir data/videos/rgb/demo --tracker bootstapir
```

## Route by feature type

Choose `--by-category` to process selected labels. This example includes
planar patches and physical points. It writes one `categorized/tracks.json`
per video under the [track directory](FORMATS.md).

```bash
video-annotate process --source-dir data/videos/rgb/demo --no-recursive \
  --by-category --categories planar physical
```

The defaults are KLT-template for `planar` and TAPNext++ for `physical`.
Saved tracker preferences can override those defaults. Unassigned and pending
references are skipped. Check the run summary for skipped IDs and failures.

Add `object_center` to the category list for [SAM masks](MASKS.md). The CLI
uses `--sam-model sam31` by default, even if the GUI used OSTrack for boxes.
For [OSTrack boxes](OSTRACK.md), run `process` with `--tracker ostrack`
separately. Install the [optional models](OPTIONAL_MODELS.md) you select.

## Render a saved track

To choose an exact original or correction, pass its `points.csv` or `tracks.json`.
This example renders a single saved correction to a new MP4.

```bash
run=data/pseudo-ground-truths/point_tracks/demo/clip.mp4/klt-template/adaptive
video-annotate render --tracks "$run/corrected/points.csv" \
  --output outputs/videos/clip-reviewed.mp4 --fps 120
```

To render a folder, match the tracker and motion model used for prediction.
`--render-only` prefers saved corrections and falls back to the original.

```bash
video-annotate process --source-dir data/videos/rgb/demo --no-recursive \
  --no-by-category --tracker klt-template --motion-model adaptive \
  --render-only --overlay-fps 120
```

## Compare versions

List available versions without encoding. Then choose one or more keys by
repeating `--version`. Repeat `--video` to include additional videos.

```bash
video-annotate compare --video data/videos/rgb/demo/clip.mp4 --list
video-annotate compare --video data/videos/rgb/demo/clip.mp4 --version original
```

`video-annotate compare --list` on its own lists videos with saved corrections.
Open `outputs/videos/point_tracks/comparisons/index.html` after rendering.
See [comparison playback and timing](USAGE.md#compare-saved-tracks).

## Preview cleanup of older point tracks

For legacy CSV tracks, check how a half-second reacquisition window would
affect original and corrected rows. The dry run leaves the files untouched.

```bash
video-annotate clean --master data/pseudo-ground-truths/point_tracks/demo \
  --reacquire-seconds 0.5 --dry-run
```

Removing `--dry-run` updates affected CSVs and metadata in place and saves
`.pre-cleanup` backups. Keep those backups to recover trimmed rows. Ordinary
rendering needs no cleanup.

[Annotation workflow](USAGE.md) · [Project overview](../README.md)
