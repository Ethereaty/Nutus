# Nutus Studio

Studio runs on one computer and processes one recording at a time. Start it from the Nutus folder with the Python environment described in the [installation guide](guide.md).

```sh
python nutus.py studio
```

Keep the terminal open. The local web server listens on 127.0.0.1 and starts your browser. Keep its session link private. Use Ctrl+C to stop it after the analysis finishes. Pass `--out /path/to/results` for a different output folder or `--video /path/to/video.mov` to open a recording at launch. No video upload or cloud account is required.

On macOS, with Xcode Command Line Tools, you can build a windowed app by running `python studio_macos/build.py` from the same environment. The app keeps a reference to that Python executable and your local output directory. Keep both in place. This is an ad hoc local build. It does not bundle Python or provide a notarized installer for other Macs.

## Try the bundled recording

After installation, run this from the repository root in the activated environment.

```sh
python nutus.py studio --video examples/synthetic/DSC_demo.MOV
```

1. Click **Load settings** below the video and select `examples/synthetic/arenas.json`. You should see two circular arenas.
2. Select **Choose background (.npy)** and open `examples/synthetic/background.npy`. Leave the measurement setting on **Position, outline and midline**. Use these settings only with the bundled synthetic video.
3. Click **Preview**. The first four frames are empty by design. Go to frame 46 and switch between the two arenas to inspect the outlines. Select **Analyze full video** to process all 181 frames.
4. To practice editing, choose **Edit midline & tips** on a frame with a visible midline. The synthetic shape has no anatomical head. Pick an end to practice the controls. Preview and full runs keep separate keyframes.

## From video to results

1. Choose **Open video**. Browse to a local file or paste its full path. Use the original recording to preserve image detail and timestamps. The example button appears only if an example is configured locally.
2. Under **Spatial scale**, enter millimeters per pixel or choose **Calibrate**. Drag a line across a known distance in the imaging plane and enter its length in millimeters. Confirm the scale for every recording.
3. Draw one arena per independently housed animal. Drag from the center to draw a circle, drag across a bounding box for an ellipse or rectangle, or click successive corners and press Enter for a polygon. Leave a gap between arenas. Select the pointer to reposition an arena or adjust its handles. Use **Save settings** to keep an editable layout. Check all boundaries before applying a saved layout to another recording.
4. Assign each arena a unique ID. Enter a typical extended body length in millimeters or choose **Measure** and drag along an extended animal. With the default threshold, an estimated length below 192 pixels gives positions only. Recheck any borderline case. This is a software routing rule, not evidence of measurement accuracy.
5. If available, choose an aligned wet blank as a full-size 0–1023 luma NPY file. See [background preparation](guide.md#calibrate-and-choose-the-arenas). Otherwise the tracker estimates a background from the beginning of the video. A stationary animal can disappear into this estimate.
6. Select **Preview** to analyze up to the first 60 decoded frames with the portable tracker. This is a real short run. Preview coverage may differ from the full recording, especially for 8K reference-format videos. Use **Run analysis** or **Analyze full video** to run from the beginning with the standard automatic tracking profile. Keep Studio open.
7. Click the trace or enter a zero-based source frame. **Go to maximum** selects the earliest maximum among valid values in the displayed series. Use **Fit selected arena**, the scroll wheel and drag to inspect fine detail. Playback is sequential and can be slower than real time. Before tracking, the frame count can be an estimate and jumping far into a long file may require decoding intervening frames.
8. Export a table or a database. **Runs** reopens completed runs with the original video in place. If a recording has moved, the files can still be read directly from the result folder. Each run uses a fresh folder. Stopped runs can leave partial files and are excluded from the run list.

## Interpret the measurements

**Coverage** reports the fraction of frames with usable positions, masks and midlines independently. An available mask can still trace the wrong object. Check original frames throughout the video. The white dot marks the centroid, dusty rose the outline, pale gold the midline and slate blue the recent path. The trail covers at most 301 frames and skips missing positions.

**Position only** omits shape metrics from the frame summary. The underlying tracker can still save masks at sufficient resolution. **Position and outline** adds projected area and relative depth. **Position, outline and midline** also reconstructs an independent 50-point midline from each usable mask.

| Output | Contents |
|---|---|
| metrics.csv | Per-frame time, arena, position and source, projected area, indentation depth, midline arc length, chord-to-arc ratio and availability fields. run_scope distinguishes previews from full runs, practice flags runs based on a configured demo (opening a synthetic file directly with `--video` leaves it at 0), and mm_per_px records the scale. Blanks mean missing or unrequested. |
| data.sqlite | Standard [reuse data](reuse.md) plus a studio_metrics table for plotting. The original axis reason codes are preserved in the observations table. |
| arenas.json | Confirmed geometry and scale bound to the original recording. |
| track/ | Original tracker output including measurements.csv, metadata, masks and quality flags. |
| job.json, summary.json, run.log | Local input paths, run settings, coverage counts and diagnostic messages. These can identify your files. |

**Relative depth** in Studio is the deepest convexity defect of the largest external contour divided by the diameter of its convex hull. The archived standalone reader at f1260fb uses the inertia major axis for its legacy metric. Keep these columns separate. **Chord / arc** divides the endpoint distance by the length of the sampled midline. The endpoints do not identify head and tail. These frame measurements do not reproduce window-level behavior classifications or establish a diagnosis. Use the command line for batch jobs, behavioral windows, separate position rescue and temporal axes.

## Local examples

A trusted full run can be reopened as an example with `--demo /path/to/run-folder`. The source video must still be present. The optional practice example on the development Mac uses a real cropped video, an approximate scale and a background estimated by grayscale closing of its first frame. It demonstrates the interface only. The source distribution does not contain that recording, its settings or its measured data.

## Correct head and tail tips

Select an arena in **Results**, then choose **Edit midline & tips**. Work on the original image at a magnification where both visible tips can be distinguished. H and T mean the visible head and tail tips. A and B are the two unordered ends of the measured midline. Nutus cannot infer anatomical identity from an unlabeled axis.

1. Pause on a clear frame. Choose **A is head** or **B is head** to use the two midline ends as a starting pair. Alternatively choose **Place H & T** and click the head tip first, then the tail tip. This works even on frames with no usable midline. Drag either dot or letter to refine it. **Swap H / T** changes the assignment on the current frame.
2. A solid pair is a manual keyframe. A dashed pair is a suggestion. Choose **Both ways**, **Forward** or **Backward** and a maximum distance in frames. The default is 15 frames on either side. These settings apply to the whole arena. **Key only** turns suggestions off. The thin track above playback shows marked frames as diamonds, suggestions in blue-gray and gaps in gray. Use the arrow keys to step, or the key navigation buttons to jump between edits.
3. **Adjacent outlines** shows the previous and next available outlines at their original coordinates, using only the immediately adjacent frames. Use **Confirm keyframe** to pin a suggestion after checking both tips. A drag also commits both points as a keyframe. **Mark unclear** leaves the frame blank and stops propagation across it. **Remove key** removes the edit or stop and recomputes nearby suggestions. Undo and redo stay available when closing and reopening the editor in the same arena. Switching arenas or runs, reloading Studio or loading a newer revision clears this history.
4. Edits save locally per run and arena. **Done** closes the editor. Reopen it to see the saved tips. Run edits live in the run's edits folder. Edits to the configured example live in example-edits under the results folder. A preview and its full run have separate edits. Original masks, axes, measurements and SQLite files remain unchanged.
5. **Tips CSV** exports one row per source frame for the selected arena, including status, H/T coordinates in original image index pixels, the supporting frame numbers, scale and run scope. For an analysis restricted to manual decisions, filter status to manual. Use head_midline_index 0 or 49 to orient the original sampled midline when available. An empty index means the pair has no reliable order relative to the measured midline. **Keys JSON** exports manual keys, stops, matching settings and an identity bound to the input and axes. Normal frame CSV and SQLite exports do not include these edits.

### Review neighboring frames

**Neighbors** shows independently cropped source images immediately before and after the paused frame. Click either preview to jump there. The crops preserve orientation but can use different magnifications. Read the labels to distinguish a saved key from a suggestion. Dashed gold curves in the previews indicate suggestions. An unmarked raw midline has no H or T. The previews update after saving, and stay on the last saved match while you draw. For displacement in the original coordinate system use **Adjacent outlines**. **Follow animal** recenters the video using the outline or available position and holds the previous view if the position is missing. Toggle it again to restore the earlier view. Panning ends follow mode.

| Control | Action |
| --- | --- |
| F | Toggle Follow animal |
| X | Swap H and T on this frame and reverse the guide if present |
| C | With Neighbors visible, save a valid suggested fit as a keyframe and advance one frame |
| R | Cycle through failed fits, missing midlines, conflicts and other frames flagged for review |
| G | Jump to the start of the next unmarked stretch. The number on the button counts frames |
| Left or right arrow | Step one frame outside a draft |
| Enter / Esc | Save or cancel the current curve draft |
| Delete / Backspace | Remove a selected interior point |
| Command or Ctrl + Z | Undo a draft change, or a saved edit outside a draft. Add Shift to redo |

**Check H/T** appears when two consecutive manual keys disagree with a continuous chain of original midline correspondences, even across an unmarked stretch. Select it to compare the two keyframes side by side. Click a preview to inspect that key and use **Swap H / T** only if the visible tips warrant it. Missing or ambiguous midlines, a time break or an explicit stop interrupt the check. This warning cannot identify the head anatomically. It never changes the matching range or edits a key.

Shortcuts apply outside text fields and selectors. Save a key only after checking it. A confirmed suggestion becomes a new source for nearby matching and may change subsequent suggestions. Review jumps wrap around and exclude deliberate **Mark unclear** stops. An empty review queue does not establish that every suggestion is correct. For runs with a midline time series, the editor switches to **Chord / arc** and restores the previous metric on exit. The chart reflects saved edits and suggestions, not an unsaved draft.

### Corrected midlines

When both tips are set, Nutus splits the external contour at the boundary samples nearest H and T. It matches points monotonically along the two sides, allowing unequal progress on the inside and outside of a bend. The initial path follows the midpoints of those pairs. It then repeatedly estimates local normals, finds the first exit from the foreground in each direction and fits a smooth path to the section centers with fixed tips. The saved path contains 50 H-to-T samples. Crossing paths and paths that leave the mask are rejected. Ambiguous silhouettes can still give plausible but incorrect curves.

**Show cross-sections** overlays a subset of the final normal sections with their center dots. Check especially the bends and end caps. Smoothing and manual constraints can move the curve away from an individual dot. **Compare original midline** shows the raw tracker line dashed. Use these views together to check the result.

### Give Nutus a midline example

1. Pause on a clear frame with a usable mask. Click or drag A or B to establish it as the head, or place both tips. On an oriented midline, drag the gold line or select **Edit curve**. The draft starts with the existing controls or editable points along the fitted curve. Dense sampled guides are simplified for editing. This approximation only replaces a saved curve after you change and save it. If the automatic fit failed, use **Add midpoints** or **Trace H → T**.
2. Click to insert a point and drag to move it. To replace the path, select **Trace H → T** and draw from head to tail, or click the head, one or more interior points and the tail. Freehand input is simplified on release. The draft previews the 50-sample shape-preserving cubic interpolation through the controls. **Save keyframe** checks the path against the mask. If the path crosses itself or leaves the mask, adjust the draft and try again. **Cancel** leaves the saved version intact. **Reset to automatic midline** keeps H and T and removes the interior controls.
3. Select **Both ways**, **Forward**, **Backward** or **Key only**. For a traced keyframe, Nutus moves the entire curve using optical flow on the signed distance fields of adjacent masks, with a forward/backward correspondence check. It combines the transported shape with section measurements in each new mask. A separate transport path avoids repeatedly shrinking the template through smoothing. Two compatible guides can contribute time-weighted proposals. A missing mask, explicit stop, unreliable transfer or disagreement can interrupt matching. A usable mask can support a guide even if a raw midline is missing.
4. Step through the suggestions and pin or correct the frames you trust. The default range is 15 frames in each direction. Neither the user drawing nor optical flow establishes anatomical accuracy. Inspect folds, branch changes, contacts and occlusions individually. Use **Mark unclear** rather than drawing across a hidden segment.

**Edited midlines CSV** exports point coordinates, fit method, length and chord-to-arc ratio. Index 0 is H and index 49 is T. The method labels are section_midpoints, manual_curve and guided_sections. A missing fit has no coordinates. **Tips CSV** includes the fit status and metrics. The chord-to-arc chart uses edited and suggested values at affected frames. Raw measurement tables, original SQLite and the study algorithms are unchanged. Editing a guide updates the separate keyframe JSON. Older tip-only edits are readable and are recomputed with the new method. Compare derived results only within a specified fitting version.

### Limits of tip-only matching

Without a hand-drawn guide, the matcher compares centered 50-point paths in both orders. It carries the tip offsets in a local tangent/normal coordinate system. If both neighboring keys reach a frame and agree, offsets are blended by elapsed time. The ordering step requires reliable tracker axes. Default gates include a chord-to-arc ratio of at least 0.40, a shift of at most 0.35 mean arc lengths and a projected tip residual of at most 0.14 arc lengths. These are engineering heuristics. They require validation against independent review before use for quantitative conclusions.
