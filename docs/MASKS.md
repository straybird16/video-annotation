# Draw and track masks

[Walkthrough](USAGE.md) · [Install SAM](OPTIONAL_MODELS.md) · [Box tracking](OSTRACK.md)

Choose the editor based on what you want to save.

| Goal | Where to go |
| --- | --- |
| Exclude the background from a patch | **References → Place references → Patch & mask → Edit patch mask** |
| Track an object's rectangle | **References → Place references → Object box** |
| Save an independent region of interest (ROI) and follow its outline | **References → SAM masks** |

## Draw a region by hand

1. Open **SAM masks**. Select the frame and choose **New ROI** for a new
   object. Use **Load saved** when revisiting an existing region.
2. Select **Polygon**, click around the outline and choose **Close polygon**.
   Alternatively, paint with a brush or use **Import mask** for a source-sized
   image. Zoom with the wheel and pan with Shift-drag.
3. Choose **Save ROI**. Drawing and saving a region works without SAM.
   Use **New ROI** for the next object.

![Mask editor showing a manually traced triangular sail in the Polygon tool](images/masks.png)

*The tint on the right sail shows the drawn region. This example uses no
segmentation model. Scroll the right panel for object and queue actions.*

## Ask SAM for an outline

With an [optional model installed](OPTIONAL_MODELS.md), select the tracker
and choose **Clicks**. Left-click inside the object and right-click on
unwanted background. Choose **Preview segmentation**. For SAM3.1 text
prompts, open **Text prompts, batch tracking and memory**.

For several objects on the **same frame**, click one object and press **N**.
Repeat for each object. Use **Undo queued** to retrieve the last prompt.
Press **Ctrl+Enter** with the image focused, or choose **Segment queued**.
The last set of clicks is included even if you skipped the last **N**.

1. In **Preview objects**, select one result and choose **Edit selected mask**.
   Left-drag to add pixels and right-drag to erase. Undo affects the selected
   mask. A fresh segmentation can replace unsaved brush edits.
2. Select the results to keep with Ctrl or Shift. Choose **Save selected masks
   as ROIs**. For one mask you can use **Save ROI**. Each ROI keeps its own ID.
3. Save before leaving the video. **Delete selected ROI** archives the saved
   reference and retains existing tracking outputs.

SAM2.1 can start from an exact mask. SAM3.1 multiplex uses clicks, a box or
text. Saving a hand-edited mask preserves the annotation even if the model
has to infer the outline again.

## Track or render

**Track saved ROI** runs one object. **Track all saved ROIs** processes the
current video. For several clips, add them to the video queue and choose
**Queue → Queued videos** at the top. Otherwise batch actions can run on
the whole library. Expand **Text prompts, batch tracking and memory**.

- **Track batch** uses saved regions. Leave **Reuse completed predictions**
  enabled to skip finished work. **Group SAM3.1 ROIs** shares computation
  while keeping the objects separate.
- **Render batch** uses saved tracks without loading SAM. Look for
  `all_rois.mp4` under `outputs/videos/rgb_masks/`. **Track + render batch**
  runs both steps.
- **Memory / limits…** controls the object count, temporal history, memory
  reserves and frame limit. SAM3.1 defaults to one object per pass and up to
  1,024 frames per window with CUDA history on GPU. Try shorter windows or
  CPU history if memory runs low. Inspect masks at window boundaries.
- **Cleanup** targets small artifacts and preserves raw masks. Its default
  threshold is 8 source pixels. The CLI switch is `--no-cleanup`.

To refresh overlays for a folder **and run missing predictions**, use this
command from the workspace root.

```bash
video-mask process --source-dir data/videos/rgb/demo --tracker sam31 \
  --overlay --skip-existing --rerender-overlays --overlay-fps 120
```

## Correct a mask

Open **Review → Object tracks → Masks / SAM**. Select the region, correct
the outline with the brush and save a separate corrected track. Interpolation
blends shapes between edited frames using signed distance. Place closer
anchors near fast motion, occlusion or a change in shape. Choose **Only
edited frames** to keep the original masks between your edits.

See [workspace paths](FORMATS.md) and [point and box review](REVIEW.md).
