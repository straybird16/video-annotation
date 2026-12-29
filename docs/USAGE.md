# From a clip to a reviewed overlay

[Home](../README.md) · [Install](INSTALLATION.md) · [References](#place-references) · [Track](#generate-tracks) · [Review](REVIEW.md) · [Render](#compare-saved-tracks)

A **reference** tells the tracker what to follow and where to start.
A **prediction** is the model's path through later frames. A **correction**
records the changes you make after watching that path. You can render saved
versions as often as you like without running the model again.

## First session

1. Place a short video under `data/videos/` in a project folder. The examples
   use `data/videos/rgb/demo/Harbor.mp4`. Any short clip with a clear detail
   will work.
2. Run `video-annotate --choose-workspace` and pick the folder **containing**
   `data`. An empty library offers to choose another workspace.
3. Open **Video library…**, select a row and check the thumbnail. Choose
   **Open selected** to work on that video.

![Video library with Harbor queued and a second unqueued clip](images/library.png)

*The checkmark means queued. Opening a video and adding it to a batch are
separate actions.* For a batch, Ctrl-click individual rows or Shift-click a
range, choose **Add selected to queue**, then use **Queued only** to verify
the list. Clearing the queue leaves your files alone.

## Place references

Open **References → Place references**. Move the timeline or enter a
zero-based **Frame** and choose **Go**. Use the earliest clear view of each
target. A target that enters later can start on its own frame.

| View | What to do | Example |
| --- | --- | --- |
| **Planar patch** | Click a distinct detail. Adjust **Patch & mask → Radius px** and click **Apply**. | A window moving with its wall. Keep moving foreground outside the circle. |
| **3D point** | Click a landmark you could identify again after a change in viewpoint. | The tip of the boat's mast, even as the shore behind it changes. |
| **Object box** | Drag from one corner to the other. Press Esc to cancel a draft. | The full boat, with as little surrounding water as possible. |

For a patch, include enough texture to distinguish it from its neighbors.
If the circle crosses a moving boundary, use **Edit patch mask** and brush
away the background. **Fit circle to mask** also moves the center. Skip that
step when the exact landmark must stay fixed. TAPNext++ and Online BootsTAPIR use only the point.

![3D point view at frame 3 with the tip of the mast selected](images/landmarks.png)

*Frame 3. The list shows the two 3D landmarks on this frame. Switch type to
see the other references. The Ref buttons jump between reference frames.*

![Object box view at frame 6 with a rectangle around the boat](images/object.png)

*Frame 6. Track 5 starts here. The status line confirms that six references
across three start frames were saved together.*

Select rows in **On this frame** to edit them. Ctrl or Shift selects several
for a radius change or removal. Expand **Properties** for labels and a tracker
preference. Choose **Save references** before tracking. **Save & next** saves
the video and moves on. Use [SAM masks](MASKS.md) for independent outlines.

## Generate tracks

![Track view with the queue selected, only planar patches checked and a completed run](images/track.png)

*One queued clip, three patch references, one saved model run. The 3D points
and box are still available to track later.*

1. Open **Track**. Pick **Current video**, **Queue** or **All videos**.
   Check the counts. **Choose videos…** switches to the queue.
2. Check the feature types to run. For a first CPU run use only **Planar
   patches**. **Unassigned (legacy)** is for older references with no type.
3. Keep **By feature type** for a mixed batch. It normally uses KLT-template
   for patches and [TAPNext++](OPTIONAL_MODELS.md#tapnext) for 3D points.
   Check **Objects** for [OSTrack](OSTRACK.md) or your installed SAM version.
   Saved tracker preferences take priority. Selecting a specific model overrides
   automatic routing and limits the available feature types. For a local
   [Online BootsTAPIR](OPTIONAL_MODELS.md#online-bootstapir) run, choose
   that model and check **3D points**.
4. Choose **Start tracking**. If predictions exist, read the list before
   agreeing to replace them. **No** cancels the run. Replacing a prediction
   can make previous corrections incompatible. An empty folder alone does
   not trigger the warning.
5. Check the final saved, skipped and error counts. If something is missing,
   check the selected types, saved start frames, required masks and model
   installation. Find the files in the [workspace map](FORMATS.md).

Open **Review** to [fix positions, boxes or visibility](REVIEW.md). For a
quick check, select **Single track**, jump to **Track start** and use
**→** to move by **Step**. Press **.** once to advance one frame.

## Compare saved tracks

1. Open **Render**. Use **Refresh saved tracks** if you just saved edits.
   **Has saved corrections** filters the list. **Select queued** reuses your
   video queue.
2. Select the videos and versions. For a before-and-after comparison, check
   **Original predictions** and **Latest corrections**. Check the number of
   overlays before choosing **Render selected**.
3. Click **Open comparisons** and use **Play together**. The default player
   is `outputs/videos/point_tracks/comparisons/index.html`.

![Render view with one video, two checked versions and two completed exports](images/render.png)

*Each checked version gets its own MP4 with all available feature types.
The counts on the right show which versions exist for the selection.*

| Version | What appears |
| --- | --- |
| Original predictions | Saved model tracks before manual correction. |
| Latest corrections | Compatible saved edits per track, including box edits and deletions. Unedited tracks use available estimates. |
| Latest corrections · smoothed | The smoothed comparison, including box position and size, with manual anchors and visibility gaps preserved. |
| Filtered boxes | Automatic box changes when there are no manual corrections. |

For the combined correction views, unreviewed boxes end before the first
center acceleration above 60 source pixels/frame². Review drafts and retimed
edits without a matching original run are excluded. For a specific named
correction use the [CLI](COMMANDS.md) or the [review export tools](REVIEW.md#save-and-compare).

Comparisons default to source resolution and one output frame per source
frame at 120 FPS. A 30 FPS clip plays four times faster at that setting.
Set the output FPS to match your clip for normal playback, or use
`video-annotate compare --source-time --fps 120` to sample fast footage at
its original speed. See [command examples](COMMANDS.md).

## Reuse your settings

![Settings view with separate model, session and overlay groups](images/settings.png)

- **Model parameters and motion** has hover help. Start with the defaults
  and see the [KLT guide](../src/video_annotation/guides/KLT_PARAMETERS.md)
  before widening a search.
- **Save & next options and session files → Save settings** stores a JSON
  session, including the queue, Track scope and object model. Reopen it with
  `video-annotate annotate --config session.json`. **Load settings** also
  accepts a [KLT-only preset](examples/klt_combined.json). A preset leaves
  the current video and annotations in place.
- **Overlay video settings** controls playback and appearance. Use **Save
  overlay settings…** for a reusable video preset. Batch comparisons always
  combine available types at the source resolution. Use the review or
  tracker-specific exports for separate outputs.

See [keyboard shortcuts](REVIEW.md#keyboard-and-mouse), [pose refinement](POSE_REFINEMENT.md)
and [terminal recipes](COMMANDS.md).
