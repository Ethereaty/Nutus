# Reusing observations offline

Run `export` on **one completed recording directory** from `track` or `run`. Keep the tracker tables, metadata and packed masks together. The command reads them without opening the video. It writes a new SQLite file and refuses to replace an existing file. It leaves the old outputs unchanged.

```sh
python nutus.py export --clip-dir example-results/DSC_demo --out demo.sqlite
python examples/read_reuse.py demo.sqlite > relative_depth.csv
```

The second command needs only the SQLite file, the reader script, Python, NumPy and OpenCV. Use a fresh CSV path. For a large recording, add `--every 10` to keep tracking rows 0, 10, 20 and so on per arena. Repeat `--arena arena_01` with other exact IDs to select a subset. The default includes every saved observation, even failed detections. Quick tracking already samples the recording. Use the exported source frames and elapsed times for both kinds of sampling.

For known individuals, supply `--animals animals.json` with a mapping such as `{"arena_01":"worm-17","arena_02":"worm-23"}`. Use distinct IDs within a recording. An unmapped animal ID is NULL. Reuse IDs across sessions only with independent identity records. A region identifies one track within one recording. The software cannot separate several animals sharing it.

## Working with one observation

From the Nutus root, use the following after creating demo.sqlite.

```python
from examples.read_reuse import open_data, metadata, decode

with open_data("demo.sqlite") as db:
    info = metadata(db)
    row = db.execute(
        "SELECT * FROM samples WHERE arena=? AND source_frame=?",
        ("arena_01", 46),
    ).fetchone()
    if row is not None:
        mask, contours, axis = decode(row)
        print(info["mm_per_px"], row["time_s"], row["position_source"])
        print(row["mask_status"], row["contour_status"], row["centerline_status"])
        if mask is not None:
            print(row["x0"], row["y0"], mask.shape, int(mask.sum()))
```

## Data dictionary for nutus.reuse.v1

One file holds one recording. `metadata.json` here means the **json column of the metadata table**. It contains one object. `arenas` stores region information. The `samples` view joins observations and individual IDs. Query it in `ORDER BY arena, source_frame` order. SQLite NULL indicates missing data. A missing row after subsetting differs from a retained observation with a failed measurement.

| Fields | Meaning |
|---|---|
| metadata · schema, recording_id, input_sha256 | Schema name, recording label, available source hashes including video or image-sequence fingerprint. File stems can repeat. Check fingerprints and experimental records when combining files. |
| metadata · native_width, native_height, mm_per_px | Original pixel dimensions and uniform scale. If scale is NULL, keep pixel units. Multiply pixel distances by scale and pixel areas by its square. |
| metadata · time_base, fps, quick_mode, sample_fps, every | Seconds per PTS tick as a fraction, nominal FPS, quick flag, requested quick rate and export stride. Do not derive elapsed time from row numbers. |
| metadata · nutus_version, processing_version, segmentation_profile, position_rescue, opencv, centerline, arena_ids | Recorded tracker versions, profile and rescue configuration when available, export OpenCV version, selected axis policy and selected arena IDs. |
| arenas · arena, animal_id, geometry_json | Exact region ID, optional user ID, saved geometry in native coordinates. Older outputs may have only an ellipse descriptor or NULL. For polygons use vertices. |
| samples · arena, animal_id, source_frame, time_s, pts | Key within file is (arena, source_frame). Zero-based original decoded frame, elapsed seconds from the first image, original presentation timestamp ticks if saved. For image sequences PTS is the image index. |
| mode, quality_flag, reason | Per-row tracking mode and original tracker outcome. A reason may also describe a successful route. |
| x_px, y_px, position_source, position_status | Selected location in native pixels, from tracker, image rescue or unknown. Status is ok or missing. A rescued position can be valid when tracking failed. |
| break_before | Original position-rescue continuity flag, 1 for a break, 0 otherwise, NULL when not recorded. Applies to the original adjacent tracking rows. Subsampling can skip breaks. Do not assume continuity across omitted or missing rows. |
| mask_centroid_x_px, mask_centroid_y_px | Full-mask centroid only, NULL for position-only observations. |
| x0, y0, w, h, area_px, major_px | Integer crop origin, width, height, foreground pixel count and inertia-ellipse major axis in pixels. The major axis is a shape statistic. It does not measure anatomical body length. |
| mask_status, contour_status, centerline_status | Independent availability. Only ok permits use. Other values include tracking_quality, quick_mode, low_resolution, detection_failed, no_mask, no_contour, not_requested, invalid_tracking, no_recent_prior, quality_rejected and geometry failures (multiple components, holes, no usable skeleton or a path outside the mask). Legacy status strings are preserved in the database. For their English equivalents, see the [Studio mapping](../studio.py#L234-L237). |
| mask, contours, centerline | Nullable binary objects. The reader returns a cropped uint8 binary array, a list of external N×2 integer chains, and a 50×2 float32 path. Missing objects return None. |
| axis_method, axis_quality | direct, prior or graph and the corresponding algorithm's coverage or recovery score. NULL without an axis. These are internal diagnostics, not calibrated confidence. |

### Coordinates and binary layout

All coordinates use native resolution, x right and y down. The crop pixel mask[r,c] lies at image index (x0+c,y0+r). Contours and axes already use absolute image-index coordinates. Full-mask centroids use pixel centers at index + 0.5 on both axes. Add 0.5 to contour or axis coordinates before directly comparing them with these centroids. Position-only records preserve the tracker or detector's reported coordinates. No axis endpoint has an assigned anatomical identity.

* Mask bytes use zlib on row-major, most-significant-bit-first packed bits. Ignore trailing padding past w×h. Holes remain in the mask.
* External chains use OpenCV RETR_EXTERNAL and CHAIN_APPROX_NONE. Each ends with (-1,-1). The concatenated pairs are first-differenced from (0,0), stored as little-endian signed int32 and zlib-compressed. Use the mask for holes or enclosed components.
* Axis bytes contain 50 consecutive little-endian float32 (x,y) pairs. Default `--centerline direct` reconstructs the independent path corresponding to `axes` key `old`. Use `--centerline v2` for the temporal algorithm. It recomputes an entire arena before selecting rows so the prior uses the original sequence. It uses memory proportional to the tracking length of one arena. Neither path imports an existing NPZ. `--centerline none` skips axis generation. Direct and none stream one observation at a time. Crops and paths can still be large over long recordings.

## Example metric and limits

The standalone reader follows the frame-level defect_depth convention in src/extract_c20.py. Select the largest external contour by area. Divide the deepest OpenCV convexity defect in pixels (fixed-point value divided by 256) by major_px. The result is dimensionless. A valid contour with no detected defect yields zero. Missing contours, undefined major axes and computation errors produce empty values with a status. This is a per-observation descriptor. Window summaries and behavior classifiers apply additional selection and aggregation rules.

Already available in tracking outputs were the measurement CSV, source times, positions, QC and packed masks, with axes available separately. This export joins them, materializes external contours, reconstructs axes and adds optional individual IDs. It cannot recover unmeasured points or unobserved anatomy. Keep the original video for visual review, appearance, independent resegmentation, new image-based position rescue, skipped frames or commands requiring video such as window. Keep original tracking outputs for rejected candidates, full QC history and alternative axis methods. No measurement validity on a new species or setup follows from a software round trip.
