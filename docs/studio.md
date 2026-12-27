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
