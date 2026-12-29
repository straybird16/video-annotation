# Video Annotation

Click a landmark, mark a textured patch or draw a box. Track it through a
video, correct the frames where it drifts and compare the results in a browser.
A short clip and a CPU are enough for your first patch track.

[Install](docs/INSTALLATION.md) · [Follow the walkthrough](docs/USAGE.md) · [Correct a track](docs/REVIEW.md) · [Compare videos](docs/USAGE.md#compare-saved-tracks) · [Use the CLI](docs/COMMANDS.md)

![References view with the lighthouse lamp selected, two window patches and the patch radius control](docs/images/reference.png)

*The editor shows the active feature type. Here the lamp is track 0. Its
circle marks the pixels the patch tracker can use. The harbor is a synthetic
scene created for this guide.*

## Open your first video

From a terminal with Conda, install the desktop app on Linux.

```bash
git clone https://github.com/straybird16/video-annotation.git
cd video-annotation
conda env create -f environment.yml
conda activate video-annotation
python -m pip install --no-deps -e .
```

Put a short clip in `my-project/data/videos/rgb/demo/clip.mp4`.
Run the command below and select **my-project** in the folder picker.
You can keep the app and your videos on separate drives.

```bash
video-annotate --choose-workspace
```

Already in your project folder? Run `video-annotate`. By default the app
looks under `./data/videos/`. See [installation and troubleshooting](docs/INSTALLATION.md)
for a permanent workspace or a custom model folder.

## First track

1. **References** → **Planar patch**. Click a recognizable detail, such as
   a window corner. Choose **Save references**.
2. **Track** → **Current video**. Check only **Planar patches**. Leave
   **Model** on **By feature type** and choose **Start tracking**.
3. **Review** → **Point tracks**. Choose the KLT track. Press **→** to
   move by the displayed step or **.** to advance one frame. If the point
   slips, mark the correct position on two frames. **Save both versions**
   keeps the original, your editable corrections with positions filled in
   between, and a smoothed copy that holds your marks fixed.
   Use **Version** to switch between them and **Render selected MP4** to
   export the one you are viewing.
4. **Render**. Select the clip, check **Original predictions** and any
   saved versions you want to compare, then **Render selected**.
   Click **Open comparisons** to play the results together.

Press **F1** in the app for the [quick guide](src/video_annotation/guides/QUICK_START.md).
Model-generated tracks are estimates. Save edits separately so you can always
check the prediction against the original video.

## Choose a workflow

| What you want to follow | Start here | Model for automatic tracking |
| --- | --- | --- |
| A textured surface moving together | [Planar patches](docs/USAGE.md#place-references) | KLT-template, included |
| A specific physical landmark | [3D points](docs/USAGE.md#place-references) | [TAPNext++](docs/OPTIONAL_MODELS.md#tapnext) or [Online BootsTAPIR](docs/OPTIONAL_MODELS.md#online-bootstapir) |
| An object's location and size | [Object boxes](docs/OSTRACK.md) | [OSTrack](docs/OSTRACK.md#installation) |
| The outline of an object | [Masks](docs/MASKS.md) | [SAM2.1 or SAM3.1](docs/OPTIONAL_MODELS.md) |

You can draw references, review saved tracks and render comparisons without
installing the optional models.

## Find your work

| Contents | Under the workspace |
| --- | --- |
| Starting points, boxes and masks | `data/reference/rgb/` |
| Point and box predictions and edits | `data/pseudo-ground-truths/point_tracks/` |
| Native mask predictions | `data/pseudo-ground-truths/<video-key>/` |
| Comparison player | `outputs/videos/point_tracks/comparisons/index.html` |

[File formats and IDs](docs/FORMATS.md) · [KLT parameters](src/video_annotation/guides/KLT_PARAMETERS.md) · [Pose refinement](docs/POSE_REFINEMENT.md) · [Jump guard](docs/JUMP_GUARD.md)

## Development

Run the small synthetic tests from the repository root in the activated
environment. Video export uses FFmpeg. The GUI needs a display.

```bash
python -m unittest discover -s tests -t . -v
```

[Milestones](HISTORY.md) · [Provenance and upstream notices](PROVENANCE.md)
