# Track and correct object boxes

You can draw boxes, review saved predictions and render overlays with the
[CPU installation](INSTALLATION.md). Add OSTrack to follow a rectangle
through a video. A saved mask works too. The app takes its tight bounding
box if no box is present, so you can track it without running SAM.

## Installation

The editor runs in `video-annotation`. It starts a separate process in
the `ostrack` Conda environment for GPU inference.

1. Place the [pinned OSTrack checkout](https://github.com/botaoye/OSTrack/tree/33b5e12586216b7fd0e95d255bd01ba44cbec759)
   in `<models-root>/OSTrack`. See [model locations](OPTIONAL_MODELS.md)
   for the parent directory.
2. Follow the setup instructions at that revision to create the `ostrack`
   environment and configure its test settings, including `save_dir`.
3. Download the checkpoint for `vitb_384_mae_ce_32x4_ep300`. Its path
   relative to `save_dir` must be
   `checkpoints/train/ostrack/vitb_384_mae_ce_32x4_ep300/OSTrack_ep0300.pth.tar`.
4. Activate `video-annotation` and launch `video-annotate` from your workspace.

Open **Settings → Model parameters and motion**, select `ostrack` under
**Edit settings for** and click **Settings…**. You can change
`repo`, `parameters`, `conda_env`,
`conda_executable` and `threads` (one CPU thread by default). The CLI
accepts the same keys in a JSON object via `--tracker-options options.json`.
If the worker cannot locate `conda.sh`, set `conda_executable` to the full
path of your Conda executable.

The [native jump guard](JUMP_GUARD.md) is optional and off by default.
Apply its source patch before setting a positive `center_acceleration_limit`
or passing `--max-acceleration`. Guarded runs have separate output folders.
You can also propose a cutoff for an existing track without the patch.

## Track a box

1. In **References**, pick the first frame where the object is clear. Choose
   **Object box**, drag across the object and select **Save references**.
2. In **Track**, choose **Current video**, check **Object boxes** and set
   **Model** to `ostrack`. Choose **Start tracking** or **Track + render**.
3. Open **Review → Object tracks → Bounding boxes**. Check the first
   occlusion or abrupt movement. OSTrack can keep predicting a box after
   an object disappears. A reported box alone cannot establish visibility.

For masks saved as separate regions, open **References → SAM masks**, save
any drafts and use the OSTrack button for the current video or **OSTrack queued / all**.
For multiple videos, see the [queue and review guide](USAGE.md).

## Run from the terminal

From your workspace, replace `demo` with your folder. The following
command also writes a box overlay at 120 FPS.

```bash
conda activate video-annotation
video-annotate process --source-dir data/videos/rgb/demo \
  --tracker ostrack --overlay --overlay-fps 120
```

The explicit CLI tracker looks for saved boxes and masks across categories,
including separate SAM regions. It skips points without either. Each object
starts on its own reference frame and tracks forward. The worker decodes
the video once and shares one network across independent object states.
Point IDs are preserved. Separate SAM regions receive unused point IDs and
keep their original region IDs in the metadata.

**Existing predictions** require confirmation in the editor or `--force`
on the CLI before replacement. OSTrack archives the previous prediction.
Check older corrections against the new run before using them.

To render saved results without inference, use `--render-only`. This
prefers saved corrections when available.

```bash
video-annotate process --source-dir data/videos/rgb/demo \
  --tracker ostrack --render-only --overlay-fps 120
```

## Correct a box

![Bounding box review with a manual rectangle around a sailboat](images/box-review.png)

*The synthetic example has one box anchor at frame 12. Enter bounds above the
image or redraw the rectangle on the video.*

In **Bounding boxes**, choose the saved model or use **Browse…** to open
`tracks.json`. Select the object ID. A dashed cyan rectangle shows the
original box and amber shows the correction.

| Task | Action |
| --- | --- |
| Move a box | Drag it with drawing mode off. |
| Resize or replace it | Enable **Draw / resize box by dragging** and drag opposite corners. |
| Enter exact bounds | Set the top-left X and Y, width and height in displayed source pixels, then choose **Set box**. |
| Mark an occlusion | Select the relevant anchors and choose **Mark occluded**. |
| End a track | Place an occluded anchor on the first frame to exclude. Under **Correction, display and export options**, choose **Stop track**. |
| Save a separate copy | Choose **Save corrections** or press **Ctrl+S**. Use **Save as…** for a named version. |

Check the interpolated center and size between visible anchors. The setting
under **After last manual label** affects all tracks with anchors. Use
**←** and **→** to move by **Step**, or comma and period for individual
frames. **Ctrl+Z** undoes an edit. **Delete** removes selected anchors.
For mask pixels, switch to **Masks / SAM**.

## Files and recovery

For `data/videos/rgb/demo/clip.mp4`, the video key is
`demo/clip.mp4`. Selecting a different queue folder keeps the
same [file locations](FORMATS.md).

| Contents | Workspace path |
| --- | --- |
| References and mask assets | `data/reference/rgb/<video-key>/` |
| Predictions | `data/pseudo-ground-truths/point_tracks/<video-key>/ostrack/tracks.json` |
| Default corrections | `corrected/tracks.json` beside the prediction |
| Box overlay | `outputs/videos/point_tracks/<video-key>/ostrack/boxes.mp4` |
| Worker log and profile | `outputs/runs/point_tracks/<video-key>/ostrack/` |

OSTrack merges the per-object text files automatically. It checks IDs,
starts, frame coverage and box values against the exported JSON, then
checks that the inputs stayed unchanged before removing the temporary
parts. Failed merges retain the inputs.

If a failed job has complete parts, substitute its manifest path below.
Omit `--keep-parts` to remove the parts after a successful merge.

```bash
run=data/pseudo-ground-truths/point_tracks/demo/clip.mp4/ostrack
video-annotate merge-boxes --manifest "$run/.ostrack-SIGNATURE/job.json" --keep-parts
```

[Back to Video Annotation](../README.md)
