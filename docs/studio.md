# Nutus Studio

Studio runs on one computer and processes one recording at a time. Start it from the Nutus folder with the Python environment described in the [installation guide](guide.md).

```sh
python nutus.py studio
```

Keep the terminal open. The local web server listens on 127.0.0.1 and starts your browser. Keep its session link private. Use Ctrl+C to stop it after the analysis finishes. Pass `--out /path/to/results` for a different output folder or `--video /path/to/video.mov` to open a recording at launch. No video upload or cloud account is required.

On macOS, with Xcode Command Line Tools, you can build a windowed app by running `python studio_macos/build.py` from the same environment. The app keeps a reference to that Python executable and your local output directory. Keep both in place. This is an ad hoc local build. It does not bundle Python or provide a notarized installer for other Macs.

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
| metrics.csv | Per-frame time, arena, position and source, projected area, indentation depth, midline arc length, chord-to-arc ratio and availability fields. run_scope distinguishes previews from full runs, practice flags example data, and mm_per_px records the scale. Blanks mean missing or unrequested. |
| data.sqlite | Standard [reuse data](reuse.md) plus a studio_metrics table for plotting. The original axis reason codes are preserved in the observations table. |
| arenas.json | Confirmed geometry and scale bound to the original recording. |
| track/ | Original tracker output including measurements.csv, metadata, masks and quality flags. |
| job.json, summary.json, run.log | Local input paths, run settings, coverage counts and diagnostic messages. These can identify your files. |

**Relative depth** in Studio is the deepest convexity defect of the largest external contour divided by the diameter of its convex hull. The archived standalone reader at f1260fb uses the inertia major axis for its legacy metric. Keep these columns separate. **Chord / arc** divides the endpoint distance by the length of the sampled midline. The endpoints do not identify head and tail. These frame measurements do not reproduce window-level behavior classifications or establish a diagnosis. Use the command line for batch jobs, behavioral windows, separate position rescue and temporal axes.

## Local examples

A trusted full run can be reopened as an example with `--demo /path/to/run-folder`. The source video must still be present. The optional practice example on the development Mac uses a real cropped video, an approximate scale and a background estimated by grayscale closing of its first frame. It demonstrates the interface only. The source distribution does not contain that recording, its settings or its measured data.

## Correct head and tail tips

Select an arena in **Results**, then choose **Edit head & tail**. Work on the original image at a magnification where both visible tips can be distinguished. H and T mean the visible head and tail tips. A and B are the two unordered ends of the measured midline. Nutus cannot infer anatomical identity from an unlabeled axis.

1. Pause on a clear frame. Choose **A is head** or **B is head** to use the two midline ends as a starting pair. Alternatively choose **Place H & T** and click the head tip first, then the tail tip. This works even on frames with no usable midline. Drag either dot or letter to refine it. **Swap H / T** changes the assignment on the current frame.
2. A solid pair is a manual keyframe. A dashed pair is a suggestion. Choose **Both ways**, **Forward** or **Backward** and a maximum distance in frames. The default is 15 frames on either side. These settings apply to the whole arena. **Key only** turns suggestions off. The thin track above playback shows marked frames as diamonds, suggestions in blue-gray and gaps in gray. Use the arrow keys to step, or the key navigation buttons to jump between edits.
3. **Adjacent outlines** shows the previous and next available outlines at their original coordinates, using only the immediately adjacent frames. Use **Confirm keyframe** to pin a suggestion after checking both tips. A drag also commits both points as a keyframe. **Mark unclear** leaves the frame blank and stops propagation across it. **Remove key** removes the edit or stop and recomputes nearby suggestions. Undo and redo apply during the current editing session.
4. Edits save locally per run and arena. **Done** closes the editor. Reopen it to see the saved tips. Run edits live in the run's edits folder. Edits to the configured example live in example-edits under the results folder. A preview and its full run have separate edits. Original masks, axes, measurements and SQLite files remain unchanged.
5. **Tips CSV** exports one row per source frame for the selected arena, including status, H/T coordinates in original image index pixels, the supporting frame numbers, scale and run scope. For an analysis restricted to manual decisions, filter status to manual. Use head_midline_index 0 or 49 to orient the original sampled midline when available. An empty index means the pair has no reliable order relative to the measured midline. **Keys JSON** exports manual keys, stops, matching settings and an identity bound to the input and axes. Normal frame CSV and SQLite exports do not include these edits.

### Corrected midlines

Dragging H or T shows a live preview. On release the gold line is refitted to the exact tip coordinates. **Compare original midline** overlays the old path with a white dashed line. The fit remains visible after **Done** and after reopening a run. The chord-to-arc trace uses corrected values on edited and suggested frames and original values elsewhere. Untouched frames keep their original distances. Coverage refers to the original tracking. A pure H/T swap reverses point order without changing the shape of the path.

For a usable mask and original midline, Nutus trims the original path at the projections of H and T and blends each residual offset into the adjacent curve. If the resulting path leaves the mask, the fallback computes a weighted path through the foreground favoring clearance from the edge and proximity to the previous axis. The result is resampled to 50 points, ordered H to T. The sampled path and its connecting segments are checked against the saved mask. A missing mask or original axis, an outside tip, or an unresolvable route leaves the fit unavailable. Manual points remain as placed. A fitted path, particularly across a self-contact, still needs review.

Use **Edited midlines CSV** for the corrected coordinates, fit method, length and chord-to-arc ratio. Indices 0 and 49 are H and T. Failed fits have blank coordinates. **Tips CSV** also includes fit status and the updated metrics. Filter by manual or suggested status as appropriate. The original frame table, SQLite and input masks remain unchanged.

### Propagation

The experimental matcher compares the centered 50-point path in both orders, independently of the direction of travel. It transfers endpoint corrections in local tangent and normal coordinates, scaled by path length. If both neighboring anchors reach a frame and agree on order, their corrections are blended by elapsed time. Opposite assignments give conflict and blank coordinates. Missing midlines, user stops, continuity breaks, large changes in position or shape, and ambiguous endpoint order interrupt matching. A manual mark with an unreliable axis is retained for that frame only.

The defaults are engineering heuristics, including a minimum chord-to-arc ratio of 0.40, a maximum shift of 0.35 mean arc lengths and a maximum residual of 0.14 arc lengths after projecting each tip into its corresponding outer third. An abrupt single-anchor tip jump can fall back to a translated prior. Minor off-mask proposals can move to nearby foreground pixels, flagged as adjusted in Tips CSV. These checks do not validate tip accuracy. The matcher does not recognize eyes, detect every occlusion, or reconstruct a hidden tip. Check suggestions against the video, especially during tight turns, overlaps and changes of direction. Leave uncertain frames unmarked or explicitly blocked.
