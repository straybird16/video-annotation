# KLT settings reference

Start with **klt-template**, **combined** and **adaptive** motion. Track a short clip before changing a setting. Compare the same difficult frames after each change.

In **Settings**, expand **Model parameters and motion**. Hover over a label for its meaning. To return here, open **Save & next options and session files → KLT parameter guide**. Use **A+** or **A−** to change the guide's text size.

## What to adjust first

| Symptom | First check |
| --- | --- |
| Patch slips onto the background | In References, resize the circle or mask out the background. The saved radius overrides the new-point default. |
| Track ends on a fast turn | Check the step limit. Raise it slightly if adjacent frames really differ that much. |
| Track ends after sustained zoom | Check the total limit relative to the first frame. |
| Point vibrates on a repeating pattern | Pick a more distinctive patch. Then try a small increase in `combined_motion_weight`. |
| Good center but missing rotation | Inspect the visible texture. The tracker can keep a reliable center even when shape is uncertain. |
| Need a smoother output curve | Try `output_smoothing_seconds` on a copy. Inspect real changes of direction at source speed. |

## How the tracker works

KLT estimates how small textured regions move. The `klt` variant checks whether optical flow goes back to the starting location. `klt-affine` fits a shared motion to several features. `klt-template` also aligns patch pixels to check for drift.

In combined mode, sparse matches propose a motion. Dense fitting compares the patch with its original appearance and can use an accepted recent appearance. A homography (H) describes a perspective warp. Adaptive motion uses a more complex warp only when the image supports it.

The patch is a circle intersected with any foreground mask. Explicit masks use foreground pixels during fitting and exclude the mask boundary from reference gradients. Corner counts and LK windows control sparse proposals. An almost flat mask may contain too little detail to fit.

The query center follows the warp. Rotation can keep the bottom of a rolling wheel nearly still while its center moves. Include only parts of the patch that share that motion.

## Motion prediction and matching

NCC means normalized cross-correlation. A high value indicates visual similarity. Repeating patterns can still give a good match at the wrong location.

The combined policy predicts eight components of the warp. These are X and Y translation, rotation, log scale, two strain and shear terms and two perspective terms normalized by the radius. Acceleration starts at zero. After two observations the tracker uses accepted measurements to estimate changes in velocity. Rejected candidates leave that history intact.

`combined_motion_weight` caps the acceleration penalty at **0.03 NCC** by default. Stronger visual evidence can outweigh it. The `motion_still_bonus` of 0.01 slightly favors staying still. Set `motion_gate=false` to disable these priors. The separate `center_smoothing` control applies to the fast policy.

A predicted or stationary warp with NCC at least `prediction_fast_threshold` (0.99) can skip optical flow and iterative fitting. Geometry, appearance and visibility checks still apply. Zero disables this shortcut.

When `prediction_search_enabled` is on, weaker matches trigger a wider local search. The tracker scores nearby motions at coarse resolution before fitting the best at full resolution. Adaptive perspective changes require independent support. Broad recovery is a separate option.

## Step and total motion limits

Use **Step limit multiplier** and **Total limit multiplier** in KLT Settings (JSON: `step_limit_multiplier`, `total_limit_multiplier`, both default **1**). Existing individual limits remain base values. Scale/anisotropy ratios use `base^multiplier`, angles/distances/shear multiply directly, and perspective uses `1-(1-base)^multiplier` capped at 0.95. Step scaling also affects displacement and registration-correction limits. Total scaling applies only to accumulated bounds. The runtime resolves multipliers once and saves actual bounds in provenance.

| Limit | Default step | Default accumulated |
|---|---:|---:|
| Singular-value scale range | 1/1.2–1.2 | 0.2–5 |
| Rotation | ±5° | Unrestricted wrapped orientation |
| Anisotropy ratio | 1.5 | 3 |
| Shear | 0.3 | 0.8 |
| Normalized perspective | 0.15 | 0.6 |
| Extra corner displacement / radius | 0.5 | 2 |

For example, step multiplier **2** permits scale **1/1.44–1.44** and rotation **±10°**; **0.5** permits **1/√1.2–√1.2** and **±2.5°**. At twice the source FPS, 0.5 is a useful starting point for similar physical motion. View FPS does not change source-time prediction. Explicit limits in older saved presets remain explicit. Load the current combined preset for this default set. These defaults are engineering bounds.

## Recovery and visibility

With `template_mode=correlation`, the `combined` policy uses `dense_iterations` for dense fits. The older `accuracy` and `fast` policies remain available. Fast masked proposals use `registration_iterations` and `registration_epsilon`. Choose `template_mode=legacy_ecc` only for the older periodic registration route.

Broad recovery is off by default. Enabling it allows an extra search after a weak local fit. A larger `correlation_max_shapes` can include perspective candidates at extra cost. Only the strongest distinct candidates receive fine alignment.

The reacquisition window defaults to 0.5 source seconds for bounded tracks. Zero stops immediately. A definite occlusion ends the patch track when `stop_on_occlusion` is enabled. TAPNext++ retains native reappearances by default. See [gaps and endings](../../../docs/REVIEW.md#handle-gaps-and-endings).

## Algorithm parameters

A preset or command-line option can override these defaults. Step limits apply between adjacent frames. Total limits apply relative to the original patch. Geometry limits can reject a fit even when it has a high image score.

| Parameter | Default | Meaning |
|---|---|---|
| `tracking_policy` | `combined` | Full sparse-H proposals plus dense fitting, soft acceleration prior and stable appearance admission. `accuracy` retains the preceding dense policy; `fast` the earlier sparse cascade. Correlation-mode template tracking only. |
| `combined_motion_weight` | `0.03` | Maximum soft center/shape prior cost in NCC units, matching the existing ambiguity margin. A larger image-score gain always wins; 0 disables it. |
| `template_stable_frames` | `3` | Consecutive accepted, motion-consistent full-pose fits before recent appearance admission in combined mode. Center-only or unstable measurements reset the streak. |
| `output_smoothing_seconds` | `0` | Optional degree-2 SG center output window in source seconds; 0 disables. Odd, at least 5 frames, visible contiguous runs only. Keeps raw centers/anchors/endings and translates full H; does not refit pose. |
| `dense_iterations` | `12` | Maximum inverse-compositional iterations per dense local fit, from 1 to 100. |
| `dense_original_threshold` | `0.93` | Below this original NCC, try a recent fallback and an independent original-shape seed; at/above it marks strong original support. `min_patch_ncc` is the acceptance floor. |
| `dense_recent_threshold` | `0.94` | Minimum masked NCC for an accepted recent-reference dense fallback. |
| `dense_homography_trigger` | `0.965` | Try supported perspective fitting when affine NCC falls below this value; larger tries more often. |
| `recovery_enabled` | `false` | Permit expensive shape/center recovery after local failure. |
| `stop_on_occlusion` | `true` | End a track on definite foreground occlusion; no occluded-frame search. |
| `min_foreground_fraction` | `0.5` | Foreground fraction required by the occlusion check, in (0,1]. |
| `center_smoothing` | `true` | Fast-policy small-center smoothing. Accuracy retains the dense subpixel optimum; its motion prior only seeds fitting. |
| `center_smoothing_px` | `2` | Source-pixel smoothing range; independent of preview size/FPS. |
| `motion_model` | `adaptive` | Start simple and upgrade with evidence; fixed similarity, affine or homography are also selectable. |
| `motion_gate` | `true` | Use motion consistency to rank combined fits or reject inconsistent proposals in older policies. |
| `motion_sigma` | `4` | Motion innovation limit in uncertainty standard deviations. |
| `motion_noise_px` | `1` | Source-pixel uncertainty floor for motion acceptance. |
| `motion_memory_seconds` | `0.1` | Recent accepted motion memory in source-video seconds. |
| `center_trust` | `0.5` | Soft center prior when ranking candidates; does not blend accepted coordinates afterward. |
| `use_recent_template` | `true` | Use accepted recent appearance alongside the immutable original. |
| `template_update_score` | `0.75` | Minimum foreground score before a valid accepted fit may refresh recent appearance from raw RGB. |
| `correlation_top_k` | `3` | Distinct correlation peaks retained for final candidate validation. |
| `correlation_max_shapes` | `81` | Shape-bank budget; up to 729 permits the full optional projective bank. Separate from legacy `correlation_max_candidates`. |
| `adaptive_max_model` | `homography` | Most flexible model adaptive fitting may use. Affine is more conservative than homography. |
| `win_size` | `21` | Odd sparse-LK window width in source pixels (at least 5); unused by direct masked alignment. |
| `max_level` | `3` | Maximum optical-flow pyramid level; sparse LK windows can use image context outside support. |
| `fb_threshold` | `1.0` | Maximum forward/backward LK disagreement in source pixels. Lower rejects more uncertain matches. |
| `min_eigenvalue` | `0.0001` | Minimum LK corner strength. Increase to reject weak or flat features. |
| `max_lk_error` | `30.0` | Maximum OpenCV LK photometric error (8-bit image units). Lower rejects poorer local matches. |
| `patch_radius` | `32` | Default radius in source pixels for newly labeled points; existing per-point radii override it. |
| `min_patch_overlap` | `0.95` | Minimum fraction of supported patch pixels inside the image after motion; range (0, 1]. |
| `min_visible_fraction` | `0.2` | Minimum real reference support shared with the current image; permits clipped edge/corner patches while retaining a support gate. |
| `min_patch_ncc` | `0.5` | Minimum consecutive-patch normalized correlation, from -1 to 1. Higher is stricter. |
| `min_patch_std` | `0.01` | Minimum grayscale standard deviation on foreground, with intensities scaled to [0, 1]. Rejects flat patches. |
| `max_displacement` | `80.0` | Maximum accepted point displacement per frame, in source pixels. |
| `max_features` | `80` | Maximum support corners per patch. More features cost more but can stabilize geometric fitting. |
| `feature_quality` | `0.01` | Shi–Tomasi corner quality relative to the strongest corner, in (0, 1]. |
| `min_feature_distance` | `3.0` | Minimum spacing between support corners in source pixels. |
| `min_inliers` | `6` | Minimum RANSAC inliers for a patch motion fit; at least 3. |
| `min_inlier_ratio` | `0.5` | Minimum consistent feature fraction; for explicit masks, minimum photometric inlier fraction (absolute normalized intensity residual ≤ 0.75). |
| `min_support_coverage` | `0.02` | Minimum convex-hull area of inlier features divided by the square patch area. |
| `ransac_threshold` | `1.5` | RANSAC inlier residual threshold in source pixels. |
| `feature_refresh_interval` | `5` | Frames between support-feature refreshes after accepted motion, or earlier if depleted; point IDs never change. |
| `min_scale_step` | `0.8` | Minimum accepted local linear scale multiplier per frame. |
| `max_scale_step` | `1.25` | Maximum accepted local linear scale multiplier per frame. |
| `max_rotation_step` | `20.0` | Maximum absolute local rotation change per frame, in degrees. |
| `max_anisotropy_step` | `1.5` | Maximum singular-value ratio per update; 1 means equal scale on both axes. |
| `max_shear_step` | `0.3` | Maximum dimensionless local/domain shear per update. |
| `max_perspective_step` | `0.15` | Maximum dimensionless projective deformation across one patch per update. |
| `max_corner_extra_step` | `0.5` | Maximum non-similarity corner displacement per update, divided by patch radius. |
| `min_scale_total` | `0.2` | Minimum accumulated local linear scale relative to the initial reference. |
| `max_scale_total` | `5.0` | Maximum accumulated local linear scale relative to the initial reference. |
| `max_anisotropy_total` | `3.0` | Maximum accumulated singular-value ratio over the original patch. |
| `max_shear_total` | `0.8` | Maximum accumulated dimensionless shear over the original patch. |
| `max_perspective_total` | `0.6` | Maximum accumulated dimensionless projective deformation over the original patch. |
| `max_corner_extra_total` | `2.0` | Maximum accumulated non-similarity corner displacement divided by reference radius. |
| `min_model_features` | `12` | Minimum supporting features before fitting affine motion. |
| `min_projective_features` | `20` | Minimum supporting features before fitting homography motion. |
| `adaptive_min_improvement` | `0.2` | Required fractional validation-residual improvement before using a more flexible model. |
| `adaptive_min_improvement_px` | `0.15` | Required absolute validation-residual improvement, in source pixels. |
| `adaptive_complexity_penalty` | `0.03` | Additional validation penalty per model complexity level, in pixel residual units. |
| `adaptive_registration_min_ncc` | `0.95` | Original-registration NCC below this triggers one supported higher-model attempt. |
| `adaptive_registration_min_gain` | `0.02` | NCC improvement required to replace an accepted simpler registration. |
| `template_mode` | `correlation` | Combined, dense accuracy or sparse fast policy; `legacy_ecc` selects the older periodic iterative route. |
| `correlation_trigger` | `0.85` | NCC below this triggers bounded dense center/pose recovery. |
| `correlation_margin` | `0.03` | Required score advantage over a distinct recovery basin; adjacent samples do not count as a rival. |
| `correlation_search_radius` | `12.0` | Maximum local center search radius in source pixels, also capped by `max_displacement`. |
| `correlation_search_step` | `3.0` | Coarse center-grid spacing in source pixels. |
| `correlation_pose_step` | `0.06` | Coarse log-scale/shear/perspective neighborhood step within the motion model and geometry bounds. |
| `correlation_angle_step` | `6.0` | Coarse rotation step in degrees. |
| `correlation_max_candidates` | `24` | Maximum ranked joint candidates considered for distinct-basin fine fitting; every selected shape/center is still coarse-scored. |
| `correlation_refine_iterations` | `8` | Maximum fine alignment iterations for at most the best candidate. |
| `reanchor_interval` | `10` | Fast-policy frames between original-reference checks; legacy ECC runs periodic iterative registration. Combined and accuracy fit the original every frame. |
| `registration_min_ncc` | `0.85` | Minimum reference-to-current normalized correlation to accept a template registration. |
| `registration_min_gain` | `0.0` | Required NCC improvement over the prealigned patch; 0 permits equal scores within tolerance. |
| `registration_min_overlap` | `0.95` | Minimum fraction of supported registration/reference pixels inside the image. |
| `registration_max_translation` | `8.0` | Maximum native-pixel displacement caused by a registration correction. |
| `registration_max_rotation` | `15.0` | Maximum rotation of a registration correction, in degrees. |
| `registration_max_scale` | `1.2` | Maximum correction scale multiplier; its reciprocal is the minimum. |
| `registration_max_anisotropy` | `0.1` | Legacy ECC: allowed singular-value ratio minus 1 when converting affine output to similarity. |
| `registration_min_observability` | `0.02` | Minimum orientation observability; low values flag uncertain rotation. Also guards legacy ECC orientation. |
| `registration_iterations` | `30` | Legacy ECC iteration budget; also used for per-frame direct masked proposals. Correlation recovery uses `correlation_refine_iterations`. |
| `registration_epsilon` | `0.0001` | Iterative alignment convergence tolerance. Direct masked alignment has a 0.015-pixel interpolation floor. |
| `keyframe_interval` | `0` | Minimum frames between candidate keyframes; 0 disables the bank. Promotion needs original-reference confirmation. |
| `max_keyframes` | `3` | Maximum stored references per point, including the immutable original; 1 keeps only the original. |
| `keyframe_min_ncc` | `0.95` | Minimum successful original-registration NCC before promoting a keyframe. |
| `keyframe_min_inlier_ratio` | `0.8` | Minimum local inlier ratio before promoting a keyframe. |
| `threads` | `1` | OpenCV CPU worker threads for KLT; Torch CPU threads for TAPNext++. |

## Processing and preview

**Settings → Overlay video settings** controls preview compression, FPS and appearance. Batch comparisons always use source resolution. A preview length limit is separate from tracking `max_frames`.

| Parameter | Meaning |
|---|---|
| `batch_size` | Consecutive frames per inference call. Blank uses the backend default; does not change source FPS. |
| `max_frames` | Maximum frames to track after the reference. Blank tracks through the end. |
| `overlay_fps` | Overlay viewing FPS only; does not change tracking, frame IDs or alignment. Blank uses source FPS. |
| `max_width` | Maximum overlay width in pixels. The source coordinates and stored tracks retain full resolution. |

## Save a session

Choose **Save settings** for a full JSON session. References and masks stay under `data/reference/rgb/`. Run this from your workspace to reopen the saved source folder, queue and tracking choices.

```bash
video-annotate annotate --config session.json
```

For a reusable KLT preset, see [combined options](../../../docs/examples/klt_combined.json). For command-line folder processing, see [CLI recipes](../../../docs/COMMANDS.md).
