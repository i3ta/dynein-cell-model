# Experimental cell tracking pilot

`cell_tracking_pilot.py` processes one movie and one continuous treatment/panel
interval at a time. It provides inspection, offline point annotations, seeded
segmentation/tracking, review video, independent reference errors, and movement
measurements. It does not launch simulations or change existing results.

## Input data and hardware

The [paper's supplementary materials](https://pmc.ncbi.nlm.nih.gov/articles/PMC10625109/#supplementary-materials)
list S3 at 8.6 MB and S9 at 33.1 MB: about 41.7 MB together. All 14 movies
total approximately 231.6 MB using the rounded sizes on that page. S4 would
add 19.1 MB. These are compressed published movies, not the original image
stacks or independent experimental replicates. The original data are available
from the authors on request according to the paper.

Start locally: no GPU is needed for this pipeline. A remote server is useful
for later large image stacks or batch processing, but manual annotation is
easiest in a local browser. The same commands run headlessly on the server;
copy the annotation HTML and review MP4 back for inspection.

Actual dimensions, decoded frames, and playback duration require the movie
files; `inspect` reports them. Playback duration is NOT biological elapsed
time. Number of usable cells and observation duration require visual review.
Do not infer either from file sizes or assume the paper's raw-image sampling
was retained in an exported movie.

Frames are decoded sequentially, not all retained in RAM or exported to disk.
As an illustration, 1,000 RGB frames at 1024×1024 occupy about 2.93 GiB
uncompressed even if the source movie is small. Inspection records this
estimate without creating that data. Annotation HTML embeds sampled JPEGs;
increase `--stride` or restrict the interval for long movies.

## Setup and inspection

Run from the repository root. Python requirements are already in `uv.lock`.
Install FFmpeg (which includes ffprobe) if needed: `brew install ffmpeg` on
macOS, or `sudo apt install ffmpeg` on Ubuntu. No OpenCV or GPU packages are
required by this script.

Download S3 using the paper's Supplemental Movie 3 link into a local data
directory outside version control, for example `/tmp/cell-tracking-pilot/S3.avi`.
Some automated requests to PMC return an HTML download/challenge page; check
that you received a valid movie. Do not rename that HTML as an AVI.

```bash
uv run python scripts/cell_tracking_pilot.py inspect \
  /tmp/cell-tracking-pilot/S3.avi --output /tmp/cell-tracking-pilot/S3
```

Outputs: `inventory.json`, `contact_sheet.jpg`, and an initial `config.json`.
Repeated inspection preserves your existing config. Original frame indices
are zero based and `stop` is exclusive. All point coordinates are full-image
pixels, even when tracking a cropped region.

Review the contact sheet and edit the config:

- Set `roi` to `[x, y, width, height]` to exclude labels, scale bars, other
  panels, and unrelated cells. Null uses the full frame.
- Set `start` and `stop` to a continuous interval without treatment or scene
  changes. Process S9 treatment phases separately.
- Set `minutes_per_frame` from timestamps/caption evidence, never playback
  FPS. Only constant biological intervals are supported; split irregular
  timelines or obtain a proper timestamp mapping before physical analysis.
  For a constant-cadence segment after a timestamp jump, set
  `time_offset_minutes` so `frame * minutes_per_frame + time_offset_minutes`
  matches the first visible timestamp in that segment.
- Set `um_per_pixel` from a scale bar in this exact panel/resolution.
- Fill `source_url`, `treatment`, and `calibration_notes`, including substrate
  and the evidence for each calibration. Unknown scales stay null.

## Manual point annotation

```bash
uv run python scripts/cell_tracking_pilot.py annotate \
  /tmp/cell-tracking-pilot/S3/config.json \
  --stride 10 --output /tmp/cell-tracking-pilot/S3/annotator.html
```

Open `annotator.html` in a browser; it works offline. For fine corrections,
generate another page with `--stride 1` and a restricted config interval. Use
the same original movie so saved annotations can be imported across pages.

1. Choose an isolated cell and a stable track ID, such as `cell_1`.
2. Select **seed** on its first frame, then click near its body center.
3. Select **reference** and mark that same landmark on later sampled frames.
   These points are held out from automatic matching.
4. Add notes for weak visibility, collisions, or uncertainty. Omit unusable
   points rather than guessing; record exclusion decisions separately.
5. Export `annotations.json`. Reimport it to resume; closing without exporting
   does not persist edits. The movie fingerprint prevents cross-movie imports.

One annotation is allowed per track/frame. A new click replaces that track's
point on the displayed frame. The browser warns about unsaved edits. Keep
an untouched independent reference file if you later turn some observations
into correction seeds, since those points are no longer held out.

A visually marked body center is not necessarily the whole-cell area
centroid. Record which landmark you use and inspect this systematic difference
when interpreting `reference_errors.csv`.

## Track and review

```bash
uv run python scripts/cell_tracking_pilot.py track \
  /tmp/cell-tracking-pilot/S3/config.json \
  /tmp/cell-tracking-pilot/S3/annotations.json \
  --output /tmp/cell-tracking-pilot/S3/tracking
```

Outputs:

| File | Purpose |
| --- | --- |
| `tracks.csv` | Per-frame centroid, segmented area, bounding box, status, and restart generation |
| `review.mp4` | Segmented outlines, track IDs, and trajectories at the source playback rate |
| `reference_errors.csv` | Position error at held-out reference frames; failed references remain listed |
| `annotations.json` | Exact input annotation copy |
| `manifest.json` | Source hash, code hash, calibration, tuning, and input provenance |

The segmentation is an initial phase-contrast approach: Gaussian background
subtraction, local variation, thresholding, closing/filling, and opening.
Tune `segmentation` against representative frames from throughout the interval.
The defaults are starting settings, not validated movie-specific values.

Review green outlines for merged cells, disconnected protrusions, collagen
artifacts, or identity errors. `max_jump_px` gates each match in image pixels;
`ambiguity_px` flags close competing matches. Matches are one-to-one. Yellow
ambiguous or border detections stop propagation. Missing detections can be
reacquired within `max_gap` frames using the same distance gate; longer gaps
require a new seed. No constant-velocity prediction is imposed.

Add a **correction** annotation at the failed frame (or a later recoverable
one), rerun into a new output directory, and review again. Corrections select
an object near that point; the reported position remains the segmented
centroid, not a substituted manual landmark. A new seed resets trajectory
continuity, and measurements never span that reset. If the segmentation is
wrong, adjust the ROI/settings; a point correction cannot fix its shape.

**Limitations:** tracks remain provisional until reviewed. There is no automatic
stage-drift correction, division handling, contour editing, or nucleus detection.
Inspect stationary grid features for drift; if appreciable, do not interpret
the uncorrected motion as biological migration. Bounding boxes and areas
describe the detected object and may omit thin dendrites. Reliable whole-cell
front/rear measurements require validated masks and are deferred.

## Measure accepted track segments

```bash
uv run python scripts/cell_tracking_pilot.py measure \
  /tmp/cell-tracking-pilot/S3/tracking --window-frames 31

# Only after verifying elapsed time calibration:
uv run python scripts/cell_tracking_pilot.py measure \
  /tmp/cell-tracking-pilot/S3/tracking --smooth-minutes 15 --window-frames 31
```

This writes `motion_positions.csv`, `motion_windows.csv`, `motion_events.csv`,
`measurement_settings.json`, and `trajectories.png`. Only `ok` detections are
accepted. Segments break at missing/rejected frames and correction seeds.
Short isolated segments cannot establish directionality. Stationary trajectories
have undefined directionality, not a fabricated value. Pixel/frame units remain
in use for unknown scales. Partial final summary windows are retained with
their actual frame bounds and sample counts.

Smoothing uses complete centered windows within each segment and discards
endpoints without a full window. An odd sample count is used and the actual
window is recorded. Keep both unsmoothed and smoothed runs if comparing them;
measurement outputs in the same folder are replaced on rerun.

Optional event classification requires both `--axis-degrees` (clockwise from
image +x) and `--motion-threshold` (window displacement in px or µm, above
measured tracking noise). It labels complete windows forward/backward/paused
and flags sign changes in adjacent moving windows. Pauses reset the reversal
test. This is a documented operational definition, not a biological ground
truth; test sensitivity to threshold and window length. The axis convention
differs from simulation scripts that measure from increasing row.

The first success criterion is one reviewed trajectory, plausible outlines,
and small held-out errors compared with the displacement being measured.
Then expand to roughly 5–10 trackable cells including slow/reversing examples.
Movie-selected cells are descriptive examples, not independent experiment
replicates or a basis for population significance tests.

## Pair reviewed cell centroids with nucleus marks

Use the same annotation page and original frame numbers for two separate
exports. In `cell-annotations.json`, add a seed near each cell body and optional
held-out body-center references. Run `track` with that export. In
`nucleus-annotations.json`, use the reference role and the **same track IDs**
to mark each corresponding nucleus. Skip frames where the landmark is unclear.
Use consecutive visible frames for window comparisons. At an 8-minute cadence,
a 32-minute window needs five consecutive paired positions and a 64-minute
window needs nine.

Review `tracking/review.mp4` first. Record any bad outlines in a CSV with columns
`track_id,first_frame_inclusive,last_frame_inclusive` and pass it with
`--exclusions`. This is optional when no additional outlines need rejecting.

```bash
out=results/cell-tracking/treated-movie-02
uv run python scripts/cell_tracking_pilot.py pair \
  "$out/tracking" "$out/nucleus-annotations.json" --output "$out/paired"
```

The output includes `pairs.csv` and `pair_settings.json`. The command only
uses detections marked `ok`, splits at missing frames and tracking restarts,
and checks that the nucleus export belongs to the same movie. It joins by
track ID and frame, so the reviewer must use matching IDs for the same cell.
Stage drift is uncorrected.

For model comparisons, the existing S3 scale file provides a provisional
model clock. Use `--movie-settings` for a new clip to apply its own ruler
and cadence without changing that clock:

```bash
s3=results/cell-tracking/S3/five-cell-body-pilot/reviewed-pairs
root=results/nuclear-catchup/long-comparison
uv run python scripts/compare_paired_migration.py \
  --movie "$out/paired/pairs.csv" --movie-settings "$out/paired/pair_settings.json" \
  --scales "$s3/comparison_provisional/settings.json" \
  --start-step 100000 --window-minutes 32 \
  --simulation normal_1 "$root/catchup_normal_seed_1/diagnostics/scoring/frames.csv" \
  --output "$out/comparison-32min"
```

Repeat with 64 minutes if both the movie and simulation have complete
windows at that duration. The window duration must be a whole number of
movie frame intervals. The simulation must have a saved centroid at every
requested observation step.

## Verification

```bash
uv run python -m unittest discover -s tests -p test_cell_tracking_pilot.py
```

Tests cover competing identities, gating, discontinuities, annotation provenance,
and a complete synthetic movie → inspection → annotation-page generation →
tracking → review-video → calibrated motion workflow. Real movie accuracy must
still be established through the reference annotations and visual review.
