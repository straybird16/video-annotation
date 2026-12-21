# Video Annotation

[GitHub](https://github.com/straybird16/video-annotation)

A desktop GUI and batch CLI for point/patch tracking, SAM mask and OSTrack box tracking,
manual correction, point-patch pose refinement and compressed MP4 overlays. Point and object annotations have
separate views and persistent IDs. KLT and manual drawing run on CPU; SAM2.1,
SAM3.1 and TAPNext++ load only when requested.

## Install and launch

```bash
conda env create -f environment.yml
conda activate video-annotation
python -m pip install --no-deps -e .

video-annotate
```

Place a video in `./data/videos/` before launching. To open another project,
run `video-annotate --choose-workspace` and select the folder containing
`data/videos`. [Installation and optional models](docs/INSTALLATION.md)

## First track

1. In **References**, choose a frame, select **Planar patch** and click
   a textured spot. Use **3D point** for a landmark or **Object box** to
   drag a rectangle. Save all types together with **Save references**.
2. In **Track**, choose **Current video**, check just **Planar patches**
   and select **Start tracking** for a CPU-only first run. For a batch,
   add videos to the queue and select the types and models to run.
   Confirm before replacing existing predictions.
3. In **Review**, choose **Point tracks** or **Object tracks**. Use
   **Single track** for optional auto-advance. Save corrections separately.
4. In **Render**, select videos and versions, then **Render selected**.
   You can compare originals and saved edits without running a model.

Press **F1** for the [quick guide](src/video_annotation/guides/QUICK_START.md).
In review, arrows move by the **Step** value and comma or period moves one frame.
See [box tracking](docs/OSTRACK.md) and [rendering](docs/USAGE.md#compare-saved-tracks).

## Workspace

The workspace is a **data location**, independent of the installed source code.
It defaults to the current directory. `--workspace` or
`VIDEO_ANNOTATION_WORKSPACE` selects it. Inputs/references/predictions live under
its `data/`; final videos and diagnostics live under its `outputs/`. File
arguments remain relative to the current working directory unless absolute.
An existing Event workspace works directly; no video or annotation migration is
required. A standalone workspace needs only its own `data/` folder.

References live under `data/reference/rgb/`, model-generated GT under
`data/pseudo-ground-truths/point_tracks/` and comparison videos under
`outputs/videos/point_tracks/comparisons/`. The CLI requires `--force` to
replace an existing prediction.

## Common commands

Run these from the workspace root, after activating `video-annotation`:

```bash
# Label points/patches, optionally run tracking and make overlays.
video-annotate annotate --source-dir data/videos/rgb/my_collection --track --overlay

# Track saved references in a folder using the session's saved settings.
video-annotate process --config session.json --overlay

# Clean existing originals and corrections on disk; preserve pre-cleanup backups.
video-annotate clean --master data/pseudo-ground-truths/point_tracks/my_collection \
  --reacquire-seconds 0.5

# Render saved predictions, preferring corrected tracks; no inference.
video-annotate process --source-dir data/videos/rgb/my_collection \
  --tracker klt-template --motion-model adaptive --render-only --overlay-fps 120

# Refine saved/corrected point patches into center, rotation and scale.
video-annotate refine --tracks data/pseudo-ground-truths/point_tracks/SEQUENCE/klt-template/adaptive/corrected/points.csv --overlay

# Separate SAM object annotation view/CLI (optional models required for inference).
video-mask annotate --source-dir data/videos/rgb/my_collection --tracker sam31
```

`python -m video_annotation` is equivalent to `video-annotate`;
`python -m video_annotation masks` is equivalent to `video-mask`.
Use each command's `--help` for its options.

- [Annotation, correction and batch workflow](docs/USAGE.md)
- [Point-patch pose refinement and timing](docs/POSE_REFINEMENT.md)
- [Reference/track formats and workspace layout](docs/FORMATS.md)
- [KLT algorithm and parameter explanations](src/video_annotation/guides/KLT_PARAMETERS.md)
- [Optional model installation and revisions](docs/OPTIONAL_MODELS.md)
- [Extraction provenance and upstream notices](PROVENANCE.md)

## Development

```bash
python -m unittest discover -s tests -t . -v
```

Tests use small synthetic arrays/videos and do not load model weights. Tk needs
a desktop for interactive annotation; FFmpeg/ffprobe must be on `PATH` for video
probing and MP4 export. The core environment contains both.
