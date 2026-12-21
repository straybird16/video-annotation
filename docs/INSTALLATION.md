# Installation

Use one named Conda environment, `video-annotation`, from any checkout. The core
environment supports the GUI, manual masks, KLT tracking, track correction and
MP4 overlays. SAM, TAPNext++ and OSTrack are optional and installed separately.

## Core environment

From this repository on Linux:

```bash
conda env create -f environment.yml
conda activate video-annotation
python -m pip install --no-deps -e .
video-annotate --choose-workspace
```

Select the folder that contains `data/videos/`. Put a short clip in that subfolder to
try the [first track](../README.md#first-track) with the CPU model.

The environment explicitly installs Python 3.12, NumPy 1.26, OpenCV 4.11, SciPy, Pillow,
Tk with Xft font rendering, fonts/fontconfig, FFmpeg/ffprobe and pip from
conda-forge. A graphical desktop is required for annotation. No event-camera SDK,
Event repository or GPU is required for the core workflow.

Check the installed runtime without loading a model:

```bash
python -c "import cv2, numpy, scipy, PIL, tkinter; print('Core imports OK')"
python -m tkinter
ffmpeg -version
```

`python -m tkinter` should open a readable Tk demonstration window. Missing SAM
leaves manual patch-mask editing available. Use `video-mask` for mask tracking
once its optional model dependencies and weights are installed. Both commands
also support `--models-root /path/to/model/checkouts`; workspace and model paths
can be set with `VIDEO_ANNOTATION_WORKSPACE` and `VIDEO_ANNOTATION_MODELS`.

## Existing environments

If you have a compatible Conda environment with the optional models installed,
activate it and run `python -m pip install --no-deps -e .` from the repository.
Keep editable model checkouts at their installed locations. Configure their
parent directory with `--models-root`.

See [SAM and TAPNext++ installation](OPTIONAL_MODELS.md) and
[OSTrack box tracking](OSTRACK.md#installation).
