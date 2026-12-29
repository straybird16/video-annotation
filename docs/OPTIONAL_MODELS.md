# Optional models

The [core installation](INSTALLATION.md) covers manual annotation, KLT
tracking, corrections and MP4 export on CPU. Install only the model you
need for the next step.

| To do this | Choose | Runtime |
| --- | --- | --- |
| Follow a physical landmark frame by frame | [Online BootsTAPIR](#online-bootstapir) | Graphics processor by default, main processor optional |
| Follow a physical landmark | [TAPNext++](#tapnext) | CUDA by default, CPU option |
| Track a mask from clicks or an exact drawn region | [SAM2.1](#sam21) | CUDA by default, CPU option |
| Segment an object with text, clicks or a box | [SAM3.1](#sam31) | CUDA with bfloat16 |
| Follow a rectangle or the bounds of a saved mask | [OSTrack](OSTRACK.md) | Separate `ostrack` environment |

## Shared setup for Online BootsTAPIR, TAPNext++ and SAM

Run these commands from the Video Annotation repository root. The examples
use Git and curl. Keep model sources and weights outside the application
repository. [models.json](../models.json) lists the source revisions,
directory names and checkpoint paths.

```bash
conda activate video-annotation
export VIDEO_ANNOTATION_MODELS="$HOME/.cache/video-annotation/models"
mkdir -p "$VIDEO_ANNOTATION_MODELS"
```

If you already have compatible models, set `VIDEO_ANNOTATION_MODELS` to their
parent folder and skip the corresponding downloads. Keep editable checkouts
in place. Use `--models-root DIR` for a single run. With neither setting,
the app looks for `src/rgb_trackers/` in the workspace first, then uses the
cache location above.

To remember the model root across terminals, run the following once and
reactivate the environment.

```bash
conda env config vars set -n video-annotation \
  VIDEO_ANNOTATION_MODELS="$VIDEO_ANNOTATION_MODELS"
conda activate video-annotation
```

Install PyTorch once in `video-annotation`. This example uses the CUDA 12.8
build. Choose a matching wheel index for your system, such as
`https://download.pytorch.org/whl/cpu` for CPU-only use.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

## Online BootsTAPIR

This model follows one or more physical landmarks as they move in the image.
“Online” means it can work from past and current frames. It runs locally.
The model estimates image positions and visibility, without estimating depth.
It uses the causal BootsTAPIR weights, distinct from original TAPIR and
TAPNext++. The two adapters share the same **source checkout** only.

1. In **References**, choose **3D point**, click a landmark and save. Each
   point can start at a different frame.
2. In **Track**, choose **Online BootsTAPIR**, check **3D points** and
   click **Start tracking**. Planar patches, boxes and unlabeled points
   are excluded. **By feature type** retains its existing default trackers.
3. In **Review → Point tracks**, choose **Online BootsTAPIR**. The estimate
   retains each reference position and later reappearances. No smoothing is
   applied on estimation. The saved positions use the displayed video's pixels.

For setup, follow the shared PyTorch instructions above. Use the TAPNet source
checkout from the next section, pinned to the [revision in models.json](../models.json).
Skip the TAPNext++ weights. Install these extra dependencies in the active
environment. For a pip-only install, the toolkit also provides the
`bootstapir` optional dependency group.

```bash
python -m pip install einshape==1.0 dm-tree==0.1.10
```

Place
[the causal weights](https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt)
at `checkpoints/bootstapir/causal_bootstapir_checkpoint.pt` under the model
folder. The loader checks the expected file size and a digital fingerprint
(SHA-256) on two reads including the exact bytes it loads. A mismatch blocks
loading. Check the file and storage before trying again.

To estimate all saved physical points from a terminal, run
`video-annotate process --tracker bootstapir` in your workspace.
Add `--device cpu` to run on the main processor instead of a compatible
NVIDIA graphics processor. For an existing estimate, use `--render-only
--overlay-fps source` to make a preview at the video's frame rate.

## TAPNext++

The adapter imports the TAPNet checkout directly. These commands install
the default 512-pixel model.

```bash
git clone https://github.com/google-deepmind/tapnet.git "$VIDEO_ANNOTATION_MODELS/TAPNextPP"
git -C "$VIDEO_ANNOTATION_MODELS/TAPNextPP" checkout 730cda1c730877cfedbe01bf87fb1cadb78a565d
python -m pip install -r requirements/tapnextpp.txt
mkdir -p "$VIDEO_ANNOTATION_MODELS/checkpoints/tapnextpp"
curl -fL https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt \
  -o "$VIDEO_ANNOTATION_MODELS/checkpoints/tapnextpp/tapnextpp_512.ckpt"
```

Run `video-annotate check` to load the model and report its configuration.
For CPU inference, add `--device cpu` to both the check and tracking commands.
In **Track**, select **3D points** and set **Model** to `tapnextpp`. The
tracker uses point coordinates only.

For `--resolution 256`, download the matching `tapnextpp_ckpt.pt` listed
in [models.json](../models.json). The file includes SHA-256 hashes for both
weights. Both models predict on a 256-unit grid. The app converts
those coordinates to the displayed video orientation and resolution.

## SAM2.1

Choose SAM2.1 to start from an exact binary mask. The app supplies oriented
JPEG frames and handles small-component cleanup, so you can skip building
the optional CUDA extension.

```bash
git clone https://github.com/facebookresearch/sam2.git "$VIDEO_ANNOTATION_MODELS/sam2"
git -C "$VIDEO_ANNOTATION_MODELS/sam2" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation \
  -c requirements/models-constraints.txt -e "$VIDEO_ANNOTATION_MODELS/sam2"
mkdir -p "$VIDEO_ANNOTATION_MODELS/checkpoints/sam2.1"
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o "$VIDEO_ANNOTATION_MODELS/checkpoints/sam2.1/sam2.1_hiera_large.pt"
```

From your workspace, run `video-mask annotate --tracker sam21`. Add
`--device cpu` for CPU inference. Select **Initialization → exact** to
use the region you draw, or keep **infer** to estimate its outline.

## SAM3.1

Get access to [facebook/sam3.1](https://huggingface.co/facebook/sam3.1)
before downloading weights. This adapter requires the **multiplex**
checkpoint and a CUDA GPU with bfloat16 support. Use SAM2.1 for exact mask
initialization.

Apply the [included patch](../patches/sam31-native-inference.patch) once
to the pinned checkout. It fixes prediction export and handling of tracking
history stored on CPU. The adapter disables FlashAttention 3, real RoPE and
model compilation.

```bash
git clone https://github.com/facebookresearch/sam3.git "$VIDEO_ANNOTATION_MODELS/sam3"
git -C "$VIDEO_ANNOTATION_MODELS/sam3" checkout f1647e8d0c1d280991f4d1b7d974c2704537fe66
git -C "$VIDEO_ANNOTATION_MODELS/sam3" apply "$PWD/patches/sam31-native-inference.patch"
python -m pip install -c requirements/models-constraints.txt -r requirements/sam31.txt
python -m pip install --no-build-isolation -c requirements/models-constraints.txt \
  -e "$VIDEO_ANNOTATION_MODELS/sam3"
```

Use the Hugging Face CLI with the account that has access.

```bash
hf auth login
hf download facebook/sam3.1 sam3.1_multiplex.pt config.json \
  --local-dir "$VIDEO_ANNOTATION_MODELS/checkpoints/sam3.1"
sha256sum "$VIDEO_ANNOTATION_MODELS/checkpoints/sam3.1/sam3.1_multiplex.pt"
```

The reference SHA-256 for the multiplex weights is
`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`.

From your workspace, run `video-mask annotate --tracker sam31`. If GPU
memory is tight, `--state-device cpu` moves tracking history to host memory.
Inference still runs on the GPU.

See the [mask guide](MASKS.md) for prompts and review, the
[jump guard](JUMP_GUARD.md) for saved tracks, and the
[project overview](../README.md) for other workflows. Model sources and
weights remain subject to their upstream terms. See the retained notices
for [TAPNet](../LICENSES/TAPNET.txt), [SAM2](../LICENSES/SAM2.txt) and
[SAM3](../LICENSES/SAM3.txt).
