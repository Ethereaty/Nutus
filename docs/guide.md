# Nutus user guide

[Project overview](../README.md) · [Nutus Studio](studio.md) · [Behavior outputs](../BEHAVIORS.md)

## Install and run the bundled example

The archive provides `nutus.py` as its command-line entry point; `python nutus.py --version` prints the release. Existing `motion.py` commands and confirmed-arena JSON files are supported. Python 3.12 is the reference interpreter. Run inside the extracted directory.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python verify.py
.venv/bin/python nutus.py run --config project.example.yaml
```

On Windows use `.venv\Scripts\python.exe`. `requirements.txt` contains version ranges. The recorded regression environment pins the direct and transitive dependencies in `requirements-lock.txt`. Interactive calibration opens a browser page served from your computer. All package analysis runs offline after installation.

The bundled example's `examples/synthetic/arenas.json` and `background.npy` are required synthetic fixtures. Keep them in the distribution. For a new recording, do not reuse these files or an archived recording's calibration; generate and confirm the inputs for the intended setup.

A successful synthetic run reports 177 qualified frames out of 181 per arena on the reference setup. Open `example-results/report.html` locally. Inspect `example-results/DSC_demo/measurements.csv` and the two JSON files under `DSC_demo/windows/`. Blank measurements are missing evidence. Choose a fresh output directory for the next run.

For regression tests, run `python -m unittest discover -s tests -v` and `python tests/check_batch.py` in the activated environment. The latter runs a separate two-recording batch in temporary storage. Keep Python assertions enabled. The example movies, including both annotation tasks, can be rebuilt with `examples/make_synthetic.py` **in a scratch copy**. The generator writes over fixtures and different encoders can change file hashes.

## Calibrate and choose the arenas

```sh
python nutus.py calibrate --input blank.mov --frame 0 --method line --out calibration.json
python nutus.py confirm --video animal.mov --calibration calibration.json --manual --out confirm.html
```

- In line mode, select two endpoints, enter their real length in millimeters and add further lines as needed. The mean of the valid line scales is used, with each line's deviation retained. The window has zoom and undo. Use `--points` and `--length-mm` for noninteractive input.
- For a dish with a known inner diameter, use `--method dish --diameter-mm 60` and mark three or more rim points. Use `--method checkerboard --grid 9 6 --square-mm 1` for a flat target with nine by six inner corners and 1 mm squares. Keep the calibration target in the animal's imaging plane.
- Use `--calibration calibration.json` or `--mm-per-px`. When both scales are supplied, the calibration file takes precedence and a difference above 2% generates a warning. Keep the calibration overlay PNG next to its JSON for batch reports.
- Open `confirm.html` locally. Add one non-overlapping region per animal, with no preset count. Omit `--manual` to start with automatic proposals. Drag circle or ellipse handles, click two opposite corners for a rectangle, or click successive vertices and choose Finish polygon. Concave outlines are allowed. Avoid crossings and leave a gap between regions. Rectangles are saved as four-vertex polygons. Polygon tracking uses the portable profile without elliptical wall contact fractions. Use the exported ID in place of `arena_01` below. With `--body-frame`, switch to a later frame to draw along a visible animal. Set the calibrated scale in millimeters per pixel, then enter a typical body length, draw a line, or explicitly accept a suggestion from `--suggest-body-length`. Confirm each arena and download `arenas.json`.
- Supply an aligned wet blank as a native-size 2-D array in the 10-bit luma scale. `python make_background.py --video blank.mov --frame 0 --out background.npy` exports one such frame. The command accepts 8-bit H.264, ProRes and image sequences and converts the selected frame to the internal 0–1023 luma scale. Pass `--sequence-fps` for an image sequence. Record a wet blank when animals spend much of the session stationary or against the rim. With no blank, the tracker estimates background from opening frames and issues a warning in the terminal and batch report.

### If the suggested outlines do not match the wells

The suggestions are **not** confirmed wells. On low-contrast footage the detector can outline the animal itself; it may also return no proposals even with an aligned wet blank. In either case, do not export the suggestions unchanged. In the editor use **Show first frame** (if the alternate body frame is displayed), remove the incorrect proposals with **Delete selected**, then add one **New ellipse** or **New circle** per real well. Drag the centre and edge handles to match the physical inside rim. The optional `confirm --geometry FILE` accepts a JSON list of `[centre_x, centre_y, radius_x, radius_y]` guesses in native image pixels; it creates editable proposals, not a confirmation.

With the real wells outlined, switch to **Show body frame** if available. Select each well, use **Draw body endpoints** or enter its measured projected length in mm, and select **Confirm body length**. Finally check the box under **Final confirmation**, then use **Download arenas.json**. Save that file where the tracking command points. Do not run `track --auto-arena` just to skip the check: it is experimental.

## Analyze a recording

```sh
python nutus.py track --video animal.mov --arenas arenas.json --out clips/animal
python nutus.py window --clips clips --clip animal --arena arena_01 --video animal.mov --first 46 --out window.json
python nutus.py axes --clips clips --clip animal --arena arena_01 --out axes.npz
```

The default output directory name comes from the input stem. `--out` accepts a fresh directory. Use `--sequence-fps 25` (or a rational rate) with an image folder. Video time comes from decoded presentation timestamps, including variable intervals. A window defaults to 2.97 seconds and 15 distinct sample frames. Choose an earlier start or a suitable sampling window if those frames are unavailable. At the original clock the default window has 89 consecutive frames, and the historical sample indices are preserved. See `motion.py track --help` for reference inputs and supported switches.

For study compatibility, confirm the original left/right ellipse geometry and a full-mode body length in the reference size band. Use an aligned background with 10-bit HEVC at 30000/1001 fps and PTS of frame index × 1001 in the 1/30000 time base. Optional optical-wall bands are a pair of NPZ files with the `ringband` array. The direct `--geometry` interface remains available for reproducing older commands. `--auto-arena` is experimental and unvalidated. Batch processing requires confirmed arena JSON. Recordings made with the same camera and arena settings may share a confirmation. For a different file, the tracker checks its first-frame rim evidence and requests reconfirmation if evidence is weak or a center or radius changes by more than the larger of 20 pixels or 2% of the relevant radius.

| Mode | Outputs |
| --- | --- |
| Full | Position, qualified silhouette, axes and eligible window scores. |
| Centroid | Position, sampled speed and path, and a centroid-aligned image-change readout. Geometry and posture are reported unavailable. |
| Refused | Reason and frame timeline with measurement fields blank. |

Confirmed body length and image scale select full or centroid mode per arena. The current default boundary is 192 px. Silhouette measurements below 192 px are unvalidated. The chosen mode stays fixed through the run. The report warns when at least 30 consecutive qualified full-mode masks have a measured major axis below 65% of the confirmed length. At original settings, confirmed full-mode lengths within the reference size band use the unmodified tracker.

`measurements.csv` uses the common columns `id,time_s,arena,x_mm,y_mm,area_mm2,length_mm,mode,quality`. A missing physical calibration leaves metric fields blank. Here `length_mm` is the inertia-ellipse major-axis length, not a traced midline. Appended columns are `source_frame` (zero-based decoded frame), `position_source` (`tracker`, `image`, or `unknown`) and `morphology_status`. A rescued position does not imply an available contour; the `quality` column is retained for compatibility. The track also saves native positions, timing and compressed masks. The axis archive stores 50-point paths in native pixel coordinates and measures arc length, absolute interior net turn and chord-to-arc ratio.

For position-only exploration, use `--sample-fps 5` or `--sample-fps 10` with confirmed arenas. Tracking samples decoded frames by presentation time. The CSV marks quick results and records the original frame indices. Quick output excludes morphology, position rescue and behavior scoring. On the 1080p development example, the median paired centroid difference was 0 mm, but quick tracking selected the rim instead of the visible animal around 47 s, producing a difference of about 6 mm. The largest discrepancies during the initial empty-pool interval were 36.5–37.1 mm. Leave this option off for quantitative analysis and study reproduction.

With a scale provided, `--position-rescue` writes separate position and continuity records. It uses image support from the existing rescue detector and retains every qualified original position. An image position fills only missing tracker positions after passing the run-consistency test. Source changes without corroboration are marked as breaks. This public merge is not numerically interchangeable with the historical study fusion. General round arenas are mapped to the detector field. For polygon arenas the optional rescue and the ellipse-based wall-contact measurement are unavailable. Coverage, position gain and errors should be evaluated separately from contour accuracy.

### Review an already tracked recording

If you used the single-recording `track` command above, use the supplied QC helper rather than running the tracker again:

```sh
python report_track.py --video animal.mov --track-dir clips/animal --out qc-animal
```

Use the same unmodified source recording. Add `--calibration calibration.json` to display its scale and companion overlay if one was saved. The helper checks the original source fingerprint, reads the existing tracking output and decodes the original footage through the selected check frames. It does not recalculate tracking or alter `clips/animal`. Open `qc-animal/report.html` to inspect position coverage, saved contours and warnings. This tracking-only report does not compute window features, midlines or fitted behaviour scores, and its random overlays are a spot check rather than a measurement of accuracy. After creating it, regenerate the same HTML offline using `python nutus.py report --run-dir qc-animal`.

## Batch processing and the offline report

Use this route when you want tracking, windows, axes and the full report together. It runs tracking; `nutus.py report --run-dir` alone is a renderer and requires `report_input.json`. Copy `project.example.yaml`, set `video_dir` and `output_dir`, and edit the track and window settings. If your working folder also contains calibration or wet-blank movies, do not point `video_dir` at that folder; omit `video_dir` and list the intended animal video under `recordings:` instead. Paths are relative to the YAML. Set `track.arenas` to the confirmed JSON for each recording. Use `recordings` for recording-specific confirmations or overrides. The optional `window_starts` list uses zero-based frame indices. Otherwise windows step by their duration or `window_step_seconds`. Use `--jobs 2` for up to two workers, or `--jobs 0` to choose a memory-limited worker count. The default is one worker. A batch distributes recordings first; for a single recording, window and axis calculations can be distributed by arena. Tracking timing is logged to the terminal.

```sh
python nutus.py run --config project.yaml
python nutus.py report --run-dir example-results
```

Open `report.html` in a browser. Start with the overview and warnings. Compare labeled outlines against the first frame, confirm the scale against the calibration overlay and inspect six seeded frame draws per arena. Yellow dots indicate position and green outlines indicate qualified silhouettes. An empty overlay or a break in a time curve indicates unavailable evidence at that time. Speed and shape curves use the stored tracking and axis outputs. Frame-difference points use the scored windows. Optional per-recording `stages` entries use `phase`, `start_s` and `end_s` to shade baseline, treatment and recovery. Low position coverage is flagged below 85%. Reports can be regenerated from `report_input.json` and its saved PNGs, with the source videos disconnected. Batch failures return a nonzero exit status. Completed measurements remain available. Review run_errors.txt, if present, and the terminal log.

![Offline report for the synthetic two-pool example](report-example.png)

## Behavior scores and reproducibility

Public `window` outputs and the manuscript's frozen model results are not interchangeable. Public window scores use the distribution's defaults: the longitudinal-contraction and apparent side-standing defaults differ from the study classifiers, and a rapid-writhing channel may be present without a fitted decision. The companion study package can replay its frozen classifiers from **archived features**. This is not a validated one-command pipeline for reproducing all six manuscript endpoints from new footage.


Use `--low-net-mm` (default 0.25 mm) or `--low-net-body-lengths`. The training-domain flag checks nominal metadata only, not lighting, calibration validity, or classifier accuracy. `window` rejects a scale more than 2% different from the tracking scale; re-track to change calibration. Enter the original label with `--culture-group "Mesostoma sp."` or the corresponding YAML field `culture_group`. Labels are retained verbatim. Leave `--study-culture` unset for external stocks, including animals of the same genus. The optional identifiers `mesostoma`, `girardia` and `dugesia` are reserved for actual study stock. Historical aliases imply no species identification. Only a compatible stock declaration, two arenas, reference clock and resolution, and supplied background pass the nominal check. This flag cannot verify acquisition quality or animal identity. For a mixed-stock recording, run separate `window` commands with the appropriate label per arena. Batch window settings cover the entire recording.

Only declared Dugesia and Girardia are eligible for apparent side-standing. Other or unspecified groups return an undetermined decision. Review [measurement limits](../CAPABILITIES.md) and the [behavior guide](../BEHAVIORS.md). Multiple animals in a single arena and head/tail identity are unsupported.

Optional baseline-dependent scores require `--clocks` pointing to a CSV with `phase,group,arena,clip,status,high_or_later_frame` (legacy `side` can replace `arena`). Use `phase=baseline` for the same animal, with a matching `--group` and arena and the baseline tracking clip ID. Use `status=visible_release` with a zero-based nonnegative frame marking the conservative upper release bound, or `status=unknown` with `0` to use the recording start. Confirm animal identity yourself; matching group identifiers cannot verify it. Baseline recordings must be tracked with the same arena ID, compatible scale and full frame rate. Multi-recording batches with clocks finish all tracks before window analysis. Baseline sampling uses the baseline clock from 60 to 240 s at 5 Hz. Matching requires a known optical wall band as well as the ellipse proxy. At least 50 baseline observations per stratum and five matched area ratios per window are required. Short baselines or missing optical bands, including native-context runs without bands, can therefore return `insufficient_matched_baseline`. `--other-postures` additionally requires a matching baseline record.

For cutpoint recalibration, supply `recalibrate.py --labels labels.csv --thresholds thresholds.json --out new_cuts.json`. Columns are `classifier,score,label` and optionally `group`. The thresholds JSON maps each classifier to its previous numeric threshold or an object containing `threshold` and `direction` (`ge` or `le`). Classifiers with numerical scores include `local_activity.centroid`, `local_activity.augmented`, `curl.rule`, `curl.motion_and_contour`, `curl.motion_contour_and_shape`, `overlap` and `sideStand`. Use `window --cutpoints new_cuts.json` to add custom decisions without retraining feature extractors. A channel lacking a continuous score, such as the compound contraction rule, cannot be calibrated from a score CSV. Inspect held-group performance when available.

### Separate study archive

The software distribution includes the synthetic example and fitted parameters. Discovery tables, study movies, reader responses and paper figures are separate. The `reproduce`, `replay_behaviors.py` and `verify.py --with-study` commands require those separate discovery fixtures. For manuscript numbers use the archived study code and its matching 0.2.1 software, preserving original checksums. See [historical identifiers](REFERENCE_IDENTIFIERS.md).

## Validation status and benchmarks

Version 0.2.1 used the measurements frozen in flatworm-motion 0.2.0 for the confirmed-arena workflow. Three complete original-format development recordings contained 9,114, 9,090 and 11,106 frames per arena. The confirmed entry matched the original native measurements, valid-frame flags and compressed masks. All 18 prespecified windows, the full centerlines, and the final position-rescue coordinates and break flags also matched. Coverage varied across the recordings. Use `SHA256SUMS` to verify the release files. Historical 0.2.0 verification included native Windows 11 with Python 3.12.10 and Linux under WSL2. The 0.2.2rc2 runtime was checked on macOS arm64.

On an Intel Core i7-12700KF under WSL2, processing one minute with two arenas took 269.31 s and peaked at 1,374 MiB for native 8K HEVC in full mode. For 1080p H.264 in centroid mode, it took 80.59 s and peaked at 136 MiB. This includes frame decoding and tracking outputs and excludes axes, behavior scoring and report rendering. Segmentation took 195.91 s and 70.75 s, respectively. A separately tested kernel variant took 247.67 s and 80.33 s. Its measurement and mask files matched byte for byte, while 8K provenance recorded a different kernel fingerprint. The reference kernel remains the default. Use a downsampled recording or the explicit quick mode for position-only analysis when appropriate.

## Known macOS issue

The pinned macOS arm64 wheels can load separate FFmpeg AVDevice libraries from PyAV and OpenCV. macOS may warn about duplicate AVFoundation Objective-C classes. The CPU-based verification and synthetic examples ran in a clean environment with that warning. If video decoding crashes, use the same package in Linux or WSL2 and retain the original source files.


## Native-context tracking for confirmed 8K recordings

This candidate separates optical scale from typical animal size and preserves real rim context during full-rate segmentation. It avoids turning the nominal arena ellipse, which is only a geometric approximation, into a hard pixel cut. The native ellipse-gated detector, contour checks and temporal quality criteria still apply. No absent contour is interpolated. This does not establish how much shape is visible in every frame. Inspect the rim, masks and failed cases with the tracking QC report.

Auto selects this path only for native 7680 × 4320 10-bit HEVC at 30000/1001 Hz with a 1/30000 clock, confirmed round/elliptical arenas, confirmed full-mode body lengths, and calibration near the reference optics (78–93 px/mm). Use `--tracking-profile portable` to request the earlier cropped, body-scaled general path. The explicit `--tracking-profile native-context` allows a different calibration but does not imply a tested acquisition system.

For matched stable lighting, supply the original aligned wet blank. For mobile animals, an optional alternative builds the 80th-percentile background from seven exact evenly spaced native frames between 3% and 97% of the same recording:

```sh
python nutus.py track --video animal.mov --arenas arenas.json --expected-arenas 2 \
  --tracking-profile native-context --background-mode recording-q80 --out clips/animal
python report_track.py --video animal.mov --track-dir clips/animal --out qc-animal
```

Do not combine `--background-mode recording-q80` with `--background`. A recording-derived background can absorb a stationary animal or leave artefacts where the animal revisits the same rim pixels. It is not a substitute for reviewing the aligned wet blank, segmentation or quality flags. Background frame indices, native PTS and an image digest are recorded in tracker metadata. For native-context tracking on supported Apple hardware `--videotoolbox` enables hardware decoding and checks that the tracking decoder is active. Default decoding uses software. `--arena-workers 2` can process wells independently on the native profile without skipping frames or splitting an animal's tracking history.

The RC tracking report can use an exact native PTS seek after verifying the source hash; when the ledger or decoder cannot prove a match it falls back to dense sequential decoding. Frame-level usability is not the same as valid midline, accurate centroid, continuous paths or validated behavior scores.

## Distribution and provenance

The MIT notice is in [LICENSE](../LICENSE). The original component inventory in `SOURCE_COMPONENTS.tsv` describes source ancestry. Use `SHA256SUMS` for the files in this version. Use [CITATION.txt](../CITATION.txt) to identify the software version. Keep experimental data, logs and local configurations outside the repository. The supplied CI workflow exercises synthetic inputs only.

## Practice tracing a path

Open [the tracing page](../annotate/index.html) from a local copy of the repository. The two practice tasks use original illustrations. They teach the controls and do not test anatomical accuracy. Select points along the body in order, then choose **Next** to save. Use **Unclear** for an ambiguous path. Export a CSV before replacing tasks or moving to another computer.

For your own recordings, work in a private copy of the `annotate` folder. In `data.js`, give each task a new unique `id`, its `image` filename, and the original crop width `w` and height `h` in pixels. Omit `illustration`. To supply context, add a local `video` filename and a numeric `target` time in seconds. Without a target, older tasks keep their 3.003-second setting. Video controls appear only for tasks with a video. Keep all identifying information and study files out of public commits.

Earlier exercise IDs refer to different images. To revisit earlier traces, use the [matching version of the tracing folder](https://github.com/Ethereaty/Nutus/tree/0698ee9/annotate) and keep the original image dimensions.
