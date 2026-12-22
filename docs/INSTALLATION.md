# Install Video Annotation

The **CPU installation** lets you draw references and masks, track planar
patches with KLT, correct tracks and export MP4s. It needs no GPU, model
weights, camera SDK or Event repository.

## Install on Linux

You need Conda and a graphical desktop for the editor. Open a terminal in
the repository folder that contains [environment.yml](../environment.yml).

```bash
conda env create -f environment.yml
conda activate video-annotation
python -m pip install --no-deps -e .
```

Conda provides Python 3.12, NumPy 1.26, OpenCV 4.11, SciPy, Pillow, Tk with
Xft font rendering, fonts, FFmpeg and ffprobe. The editable install uses
this checkout directly, so keep the folder in place.

If you already have a compatible `video-annotation` environment, skip the
creation step. Activate it and run the pip command from your chosen checkout.

## Open your first video

1. Choose a workspace folder. Create `data/videos/rgb/` inside it and put a
   short clip there. For example, use `my-project/data/videos/rgb/demo/clip.mp4`.
2. Run `video-annotate --choose-workspace` and select `my-project`. The
   library searches all folders under `data/videos/`.
3. In **References**, select **Planar patch**, click a textured spot and
   choose **Save references**. In **Track**, select **Current video**, check
   only **Planar patches**, set **Model** to `klt-template` and choose
   **Start tracking**.

Open **Review → Point tracks** to inspect the result. Press **F1** in the
editor for quick help or follow the [annotation and review guide](USAGE.md).
The workspace keeps annotations and predictions under `data/` and rendered
videos and logs under `outputs/`. See [file locations](FORMATS.md).

## Return to a workspace

Activate `video-annotation` in each new terminal. By default, `video-annotate`
opens the current directory. Both `video-annotate` and `video-mask` accept
these location settings.

| Location | Command option | Environment variable |
| --- | --- | --- |
| Folder containing `data/videos/` | `--workspace DIR` | `VIDEO_ANNOTATION_WORKSPACE` |
| Parent of model checkouts and `checkpoints/` | `--models-root DIR` | `VIDEO_ANNOTATION_MODELS` |

An explicit option overrides its environment variable. Relative file arguments
such as `--source-dir` still resolve from the terminal's current directory.

## Check the installation

Run these checks in the activated environment. They load no model weights.

```bash
video-annotate --help
python -c "import cv2, numpy, scipy, PIL, tkinter"
python -m tkinter
ffmpeg -version
ffprobe -version
```

Close the Tk demo after checking that its text is readable.

| Problem | What to check |
| --- | --- |
| The Tk demo fails to open | Check the desktop session and Tk installation. |
| No playable videos appear | Select the folder containing `data/videos/`. Try `ffprobe` on the clip. |
| A comparison export fails | Look for `ass` in `ffmpeg -filters` and `libx264` in `ffmpeg -encoders`. |

See the [project overview](../README.md), add [SAM or TAPNext++](OPTIONAL_MODELS.md)
for masks or point tracking, or install [OSTrack](OSTRACK.md) for boxes.
The [jump guard](JUMP_GUARD.md) can propose cutoffs for existing tracks
without loading a model.
