# From a video to a corrected track
Open Video library and choose Open selected for one video. To process several, select files with Ctrl or Shift and add them to the queue. Original videos stay unchanged.

## 1. Place references
Select a type and use the timeline or enter a frame number. Each reference starts at the frame you choose. Switch types or frames freely, then Save references for the whole video.

| Feature | How to place it |
| --- | --- |
| Planar patch | Click a textured spot that moves as one surface. Adjust its radius if the circle includes another surface. |
| 3D point | Click an identifiable physical landmark, such as a corner where two walls meet. |
| Object box | Drag from one corner of the object to the opposite corner. Esc cancels a draft. Use SAM masks for separate mask prompts. |

## 2. Track
Choose Current video, Queue or All videos and check the feature types. By feature type uses KLT-template for patches, TAPNext++ for points and OSTrack for boxes. Saved tracker preferences apply. Choose one model to override them. Online BootsTAPIR follows 3D points in the image. It uses the current and earlier frames and does not measure depth. Select 3D points, choose Online BootsTAPIR, then Start tracking.
For a first CPU-only run, try one planar patch with KLT-template. Other models need their own installations. Settings → Model parameters and motion lets you edit the model parameters. Hover over a parameter name for help.
Outputs go under data/pseudo-ground-truths. A prompt lists existing predictions before replacement. Choosing No cancels the whole run. Replacing predictions can make older corrections incompatible.

## 3. Review
Choose Point tracks or Object tracks, then choose the saved model and type. All in type shows neighboring tracks. Single track lets you advance a chosen number of frames after a correction.
Select a track ID and choose Track start. Click to place a point anchor. Drag a box to move it or enable Draw / resize to replace it. Place a second anchor and check the frames in between. Save both versions keeps an editable Interpolated copy with the in-between frames filled in, plus a Smoothed copy that reduces jitter and holds your anchors fixed.
Choose Version to see Original, Interpolated or Smoothed. Edit anchors in Interpolated. Render selected MP4 makes a video of the chosen track file. Keep Source speed checked for the original frame rate.

## Keyboard and mouse

| Shortcut | Action |
| --- | --- |
| Left / Right | On the reference image, move ten frames. In review, move by the displayed step. |
| , / . | Move one frame backward or forward. Click the image area or leave text fields before using shortcuts. |
| Mouse wheel | Zoom the view. Shift-drag pans and Fit resets the view. |
| Ctrl+Z / Ctrl+S | Undo an edit or save corrections in point and box review. |
| Up / Down | Select a manual anchor in the list. Delete removes selected anchors. |
| F1 | Open this guide. Esc closes it. |

## 4. Render
Select the videos and original or corrected versions, then choose Render selected. Use Open comparisons to play the results together. Rendering saved data does not load a tracker. By default comparisons go to outputs/videos/point_tracks/comparisons.

## Change workspace
Launch video-annotate --choose-workspace and pick the folder containing data/videos. You can also pass --workspace DIR. The installation can live elsewhere.
