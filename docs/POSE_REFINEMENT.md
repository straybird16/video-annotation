# Refine point and patch poses

Pose refinement estimates how a patch moves, turns and changes size in the
image. Start with a [saved point track](FORMATS.md). If it already has the
poses you need, **Render existing pose (no fitting)** makes a preview directly.

## Run a first refinement

1. Save pending track corrections. Open **Review → Refine pose** and select
   **Use current tracks**. Check the path, or use **Browse…** to choose an
   original or corrected `points.csv` or `tracks.json`.
2. Leave **Shared patch tracker** selected. Blank point IDs, patch radius and
   maximum frames use all IDs, their saved patches and the full track interval.
3. Leave **Keep existing poses** checked to fit missing poses. Enable **Render
   overlay after refinement** and select **Run refinement**.
4. Open the overlay folder and check a turn, an occlusion and the end of the
   track. Use **Open refined-track folder** to find the saved result.

From the workspace root, replace the example path with your prediction or
correction folder. The first command fits missing poses and renders a preview.
The second renders the saved result again at 60 FPS without fitting.

```bash
run=data/pseudo-ground-truths/point_tracks/demo/clip.mp4/klt-template/adaptive
video-annotate refine --tracks "$run/points.csv" --overlay
video-annotate refine --tracks "$run/refined-patch_hybrid/points.csv" \
  --render-only --overlay-fps 60
```

| Goal | Control |
| --- | --- |
| Check one point on a short interval | Add `--point-ids 0 --max-frames 60 --output-dir "$run/pose-test"`. The interval starts at the earliest query frame in the file. |
| Refit accepted poses | Clear **Keep existing poses** or use `--no-fill-missing`. Choose a new output directory to keep an earlier result. |
| Limit only the preview length | Use `--render-max-frames 60`. Preview FPS changes playback speed independently of source timing. |
| Fill short gaps only in a preview | Choose **Interpolate short gaps when rendering existing pose** or use `--render-only --interpolate-existing`. The source track stays unchanged. |
| Process several videos | Select **Queue → Queued videos** or **All videos**, then use **Refine batch scope** or **Render batch scope**. Batch rendering prefers saved refinements for the selected method when available. |

**Before recomputing**, check the destination. Matching results can be reused.
During fitting, **Force recompute** (`--force`) replaces the managed result
folder and also refits accepted input poses. A rejected replacement leaves the
pose unavailable in that result. The original track stays intact. To compare two
methods, clear **Keep existing poses** so both methods actually run.

## Read the preview and saved fields

A dot marks a visible center. An outline shows the reference circle transformed
by the saved warp, or a scaled circle when only local pose is available. A
clockwise arrow points up at zero rotation. A visible point may have no outline,
and a patch with usable scale may have no reliable arrow. Symmetric textures can
make orientation ambiguous even when the center is easy to follow.

| Field | How to use it |
| --- | --- |
| `visible`, `x`, `y` | Check visibility before using the center. A successful fit can adjust the center in the new track. |
| `pose_valid`, `scale_valid`, `rotation_valid` | Check each component you use. A stored candidate angle alone does not establish a reliable rotation. |
| `rotation_degrees`, `rotation_unwrapped_degrees` | Clockwise image rotation relative to the initialized reference. The unwrapped angle follows turns across the ±180° boundary. |
| `scale` | Image scale relative to the reference. A value of 1.2 gives a local radius of 1.2 times the reference radius. |
| `homography_valid`, `warp_h00` through `warp_h22` | A valid 3 × 3 matrix maps source pixels from the recorded pose reference to the current frame. Use `pose_reference_frame` and `pose_reference_x`, `pose_reference_y` for its origin. |
| `fit_valid`, `rotation_fit_valid` | Validity of the original fit before gap filling. |
| `center_scale_interpolated`, `rotation_interpolated`, `pose_source` | Identify inferred values separately for each component. |

For affine and projective fits, the local Jacobian `J` at the query gives the
polar rotation and area-equivalent scale `sqrt(det(J))`. These values describe
the neighborhood of that point. The diagnostic `bbox_scale` measures the
extent of an axis-aligned box and can change as the patch turns.

### Output files

Results go beside the input in `refined-<method>/` by default. Original and
corrected inputs therefore have separate destinations.

| File | Purpose |
| --- | --- |
| `points.csv` and `points.json` | Combined centers, visibility, pose fields and source information. The file retains all input IDs, including those outside a test selection. |
| `tracks.json` | Public combined result for JSON input. Use this file to reopen a refined collection. |
| `reference_masks/` | Copies of required patch masks. |
| `refinement.json` | Method, settings, selected IDs, file checksums and timing. |
| `point_<ID>/pose.raw.csv`, `pose.csv`, `pose.json` | Diagnostics when fitting runs. Compare the raw estimates with the final gap pass and inspect reasons, scores and reference changes. |

A fully posed input can skip estimation. A partial fit may process neighboring
frames for context while keeping accepted poses in the combined file. Use that
file for review. Per-point diagnostics use nominal source time (`frame / fps`)
and `h00` through `h22` for the warp. [Public JSON timestamps](FORMATS.md#unified-json-tracks)
use source presentation time when available.

MP4s live under `outputs/videos/point_pose/`. Adjust **Overlay settings** to
change labels, width, opacity or outline. Defaults are a one-pixel stroke,
70% opacity and no dark outline. **Save settings…** in Refine pose includes
both fitting and overlay options. Loading a preset clears **Force recompute**.
The timing panel separates fitting, decoding, gap filling and rendering. A
cached run can show earlier fitting costs alongside the current render time.

## Choose a method

The fixed patch is the saved circle intersected with its optional foreground
mask. The fitter looks for prediction-time support first, then the human
reference, with a 32-pixel radius fallback. `--patch-radius` overrides the
radius in source pixels. `--patch-size 128` controls the numerical grid for
resampled methods. Transporting a reference mask follows the estimated warp
without producing a fresh segmentation each frame.

| `--pose-method` | What it fits |
| --- | --- |
| `patch_hybrid` | Default. Shares the KLT point tracker's adaptive motion, foreground correlation and temporal checks. A center can survive an uncertain pose. |
| `similarity` | Fast correlation fit for translation, rotation and uniform scale. |
| `similarity_homography` | Tries a projective correction with OpenCV ECC and can retain a validated seed. |
| `similarity_ic_homography` | Uses inverse-compositional Lucas–Kanade (IC-LK) for the guarded projective correction. |
| `ecc_affine` | Requires an accepted ECC affine fit. |
| `ecc_homography` | Requires an accepted ECC projective fit. |
| `inverse_compositional` | Requires an accepted IC-LK projective fit. |
| `klt_ransac` | Fits a homography from sparse optical flow with RANSAC. Feature centers lie on the foreground, but the flow windows can extend past it. |
| `anchored` | Legacy fusion of original and recent correlation fits, with independent recovery from the initial patch. |

### Tune a difficult track

Try changes on a short interval in a separate output folder. Check both the
recovered frames and any new drift. `video-annotate refine --help` lists all
options.

- **Sudden pose changes.** The motion check is on by default. It uses accepted
  motion with `--motion-sigma 4`, a noise floor of `--motion-noise-px 1` and
  `--motion-memory-seconds 0.1`. Hidden samples skip appearance updates.
- **Drifting appearance.** Geometric fits compare the original with a recent
  accepted template. Defaults require foreground normalized cross-correlation
  (NCC) of 0.70 and overlap of 0.60. Updating the template requires NCC of 0.75
  plus reliability checks. The original is checked every 10 frames and on
  recent failure, with a 0.03 preference when scores are close. Try
  `--no-recent-template` to freeze appearance. Sparse KLT still uses successive
  frames for optical flow.
- **A nearby missed center.** For `patch_hybrid`, `--recovery-enabled` allows
  a more expensive search with a default 12-pixel radius. Add `--center-search
  --search-radius 64` to widen it. The default `--search-shapes 81` limits
  candidate shapes per reference and seed. A budget of 729 allows the full
  projective search. Wider searches can pick up similar nearby textures.
- **Other methods with noisy centers.** `--center-search` enables translation
  proposals around the motion prediction. Defaults use `--search-trigger 0.75`,
  `--search-radius 64`, `--search-top-k 3`, `--search-interval 5` source frames
  and `--center-trust 0.5`. On consecutive frames, NCC of 0.60 gives a 32-pixel
  search radius. NCC of 0.50 or lower gives the full 64 pixels. The local
  solver still checks each chosen proposal.

### Solver defaults

| Controls | Defaults and interpretation |
| --- | --- |
| Correlation | `--min-score 0.75`, `--reference-interval 10`, eight full and fast iterations, up to 2,500 fast samples. `--full-search` disables the fast path. |
| Scale and center | `--scale-limit 1.6` bounds the ratio to the current hint. `--center-limit 0.3` bounds local corrections as a fraction of patch radius. |
| Geometric templates | `--geometric-min-score 0.70`, `--template-min-overlap 0.60`, `--template-update-score 0.75`, `--original-check-interval 10`, `--original-score-slack 0.03`. |
| ECC and IC-LK | `--ecc-iters 45`, `--ic-iters 20`, `--ic-stride 2`. Guarded corrections use `--min-gain 0.0025`. |
| KLT | `--klt-max-points 200`, `--klt-min-distance 4`, `--klt-window 21`. Spacing and window size are in source pixels. |

NCC, the correlation seed score and KLT's inlier ratio measure different
properties. Check the original image before accepting a high-scoring fit.

### Legacy fusion

`anchored` weighs angle and log scale separately. With two acceptable fits,
the weight on the original depends on score difference and disagreement.

```text
logit(weight) = logit(preference) + ln(4) ×
                ((original_score - recent_score) / score_delta + min(disagreement², 100))
```

The default preference is 0.8. A score advantage of 0.05 multiplies the
favored fit's odds by four. Disagreement is the wrapped angle difference divided
by 10° or the absolute log scale ratio divided by `log(1.1)`. An original fit
below the minimum score gets zero weight. Independent scale recovery spans
0.25 to 4 times the initial size. These weights are configurable heuristics.

## Fill short pose gaps

The default final pass uses `--gap-seconds 0.1 --gap-neighbors 2`. At 240 FPS,
that allows at most 24 missing pose frames. The point must remain visible, the
source frames must be consecutive and two raw accepted samples on each side
must support consistent local motion. Previously filled rows cannot serve as
evidence. The pass never extends a track or invents a homography.

Centers interpolate linearly, scales in log space and rotations along the
unwrapped angle. Angle gaps can be filled separately. A half-turn ambiguity
blocks angle interpolation. The trend checks allow the larger of two pixels
or 15% of the scaled radius for center, 0.05 for log scale and up to 5° for
rotation.

Use `--gap-neighbors 1` for simple endpoint interpolation without the trend
check. Set `--gap-neighbors 0` or `--gap-seconds 0` to disable filling.

[Annotation workflow](USAGE.md) · [File formats](FORMATS.md) · [Project overview](../README.md)
