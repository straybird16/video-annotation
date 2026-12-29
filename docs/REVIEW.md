# Correct a saved track

[Walkthrough](USAGE.md) · [Boxes](#correct-a-box) · [Masks](MASKS.md) · [Shortcuts](#keyboard-and-mouse)

A manual **anchor** is a correction at one source frame. The editor fills the
interval between anchors. For a first repair, make three checks. Find the
last correct frame, fix the drift, then inspect a frame between the two.

## Open the right version

1. In **Video library…**, open the source clip. Choose **Review → Point tracks**
   for patches and landmarks or **Object tracks → Bounding boxes** for boxes.
2. Select the **Model** that produced the prediction. **Version → Original** opens the
   model output. **Reload** looks for a compatible correction. Use **Browse…**
   for a specific track file. Check the caption before editing.
3. For points, choose the **Type**. Select **Track ID** and **Track start**.
   Switch from **All in type** to **Single track** for a crowded frame.

## Correct a point

![Point review with track 0 selected, step 8, auto-advance 4 and two manual anchors](images/review.png)

*Step and Auto-advance are independent. Here the arrow keys move eight
frames. Setting an anchor at frame 8 moved the view to frame 12.*

- Zoom over the target and click the correct location. For numeric placement
  enter **X** and **Y** and choose **Set anchor at X/Y**. Scroll the inspector
  on the right to reach the controls below the anchor list.
- To limit the change, anchor a known good position on either side of the
  drift. Check the frames in between and add closer anchors on curves or
  sudden turns. Cyan marks the original and amber the corrected position.
- In **Single track**, turn on **Auto-advance** to move a fixed number of
  frames after each placement. Use one for a difficult interval. Switch it
  off to stay on the edited frame.
- Expand **Correction, display and export options** for **Recent trail**
  and **Patch pose**. A center can be valid without a reliable pose.
  Changed positions do not inherit an old warp. [Refine pose](POSE_REFINEMENT.md)
  if you need new geometry.

## Correct a box

![Object review with Draw / resize box by dragging enabled and one box anchor on frame 12](images/box-review.png)

*An example box track imported for the walkthrough. The editor shows the
top-left corner, width and height in source pixels.*

Leave **Draw / resize box by dragging** off to move a box. Turn it on and
drag opposite corners to replace the rectangle. For exact coordinates, edit
the four fields and choose **Set box**. Check the size as well as the
position between anchors. See [OSTrack](OSTRACK.md) for automatic boxes and
[mask review](MASKS.md#correct-a-mask) for pixel edits.

## Handle gaps and endings

Select an anchor and use **Mark occluded** when the target disappears.
Place a visible anchor at a verified return. To cut off a track permanently,
mark the **first frame to exclude** as occluded and use **Stop track**.

**After last manual label** applies to tracks with anchors. Check the
setting before saving.

| Choice | What happens after the final anchor |
| --- | --- |
| Keep original tail | Continue with the remaining model estimates. |
| Reconnect to original | Join a later valid prediction. A blank reconnect frame uses the next valid one. |
| Stop track | End at a visible final label or immediately before an occluded final label. |

The reacquisition grace applies to bounded tracks in source seconds.
TAPNext++ and Online BootsTAPIR retain native reappearances by default. **Delete anchor** removes
a correction. **Delete track** removes the whole ID from the edited result.
Use **Undo** if you choose the wrong one. For an abrupt jump, [preview a
cutoff](JUMP_GUARD.md) in a separate version.

## Save and compare

1. Choose **Save both versions**. This leaves the model output intact and
   opens **Interpolated**, the editable copy with your anchors and the
   positions filled in between. The default file is `corrected/points.csv`
   for point tables or `corrected/tracks.json` for box collections.
2. Use **Version** to switch between **Original**, **Interpolated** and
   **Smoothed** at the same frame. The smoothed copy sits in
   `corrected/smoothed/`. It reduces jitter while keeping the starting
   positions, manual anchors and visibility gaps. Return to **Interpolated**
   for further edits.
3. Choose **Render selected MP4** to create a video of the selected
   version. Leave **Source speed** checked to use the source's nominal frame
   rate. Every source frame in the track interval gets one video frame,
   subject to your rendering limit. This preview does not reproduce variable
   frame delays. Switch versions and repeat to compare. Rendering a saved
   version uses its stored positions without another smoothing pass.

For an editable copy only, **Save corrections** or Ctrl+S updates the
interpolated version. An out-of-date smoothed copy is hidden until you save
both again. When asked about replacing another saved correction, choose
**No** to keep your draft open.

- Use **Save as…** to keep an alternative. For repeatable batch exports,
  choose **Named track** in the expanded options and use the same relative
  name for each video.
- **Render selected MP4** can save pending edits. To inspect only saved
  versions, use [Render](USAGE.md#compare-saved-tracks).
- Keep each track with its sidecars, original and linked assets. See
  [file formats](FORMATS.md#predictions-and-corrections).

## Keyboard and mouse

Use the image area for navigation. A focused text field or anchor list
handles its own keys.

| Action | Control |
| --- | --- |
| Previous or next source frame | `,` or `.` |
| Jump backward or forward | ← or → moves by **Step** in review, by 10 frames in reference placement |
| Zoom and pan | Mouse wheel or − / + to zoom, Shift-drag or middle-drag to pan, **Fit** to reset |
| Select anchors | ↑ / ↓ in the list, Ctrl-click individual rows, Shift-click a range |
| Delete selected anchors | Delete or Backspace removes the selection and highlights the nearest remaining anchor |
| Undo or save corrections | Ctrl+Z or Ctrl+S |
| Open quick help | F1 |
