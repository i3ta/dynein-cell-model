# Does the nucleus consume the active front?

`scripts/nuclear_catchup.py` prepares and analyzes a controlled intervention
using the exact `screen_005` settings stored in the completed screen campaign.
It does not change the existing campaign or add persistent polarity.

## Experiment

Three new trajectories per seed use the same masks, parameters and random seed:

| Variant | Before step 100,000 | From step 100,000 onward |
| --- | --- | --- |
| normal | Normal nuclear updates | Normal nuclear updates |
| slow | Normal nuclear updates | Multiply nuclear protrusion and retraction acceptance probabilities by 0.5 |
| fixed | Normal nuclear updates | Multiply both acceptance probabilities by zero |

Runs end at step 250,000 by default, covering the `screen_005` reversal near
step 200,000. Fields and masks are saved every 1,000 steps rather than every
5,000. This changes observation frequency, not integration timestep. Expect
roughly 6 GB of full-field HDF5 per run at the current grid size. No full state
checkpoint is used: each variant reruns the shared initial trajectory.

The C++ fields `nuc_mobility` (default 1) and `nuc_mobility_start` (default 0)
control the intervention. Existing configurations retain their old behavior
and do not consume additional random draws. The multiplier is applied to both
nuclear phases, including the deprecated path. It changes accepted boundary
updates; it does not prescribe an exact centroid speed or represent a calibrated
physical drag. Cell updates and signal equations continue unchanged. Unlike
changing `dyn_basal`, it leaves the relative basal/directional weighting intact.

At the saved step 100,000, the intervention has not yet executed: it first acts
during the update from 100,000 to 100,001. The analysis checks exact equality of
the initial and intervention snapshots across variants. C++ tests check matching
fields and RNG state before the intervention. Afterward, different acceptance
histories lead to different random trajectories; the same seed does not make
post-intervention cell/adhesion events identical.

## Commands

Sync the source changes to the GPU server. Run from its repository root:

```bash
uv sync --locked
uv run python scripts/nuclear_catchup.py prepare
uv run snakemake --cores 4 nuclear_catchup --dry-run --resources simulations=1 \
  --configfile experiments/nuclear_catchup.yaml
uv run snakemake --cores 4 nuclear_catchup --resources simulations=1 \
  --configfile experiments/nuclear_catchup.yaml
```

Preparation creates `experiments/nuclear_catchup.yaml`, refusing to replace an
existing file. It reads `results/migration-screen/pilot-01/campaign.json` and
copies complete candidate settings and CUDA workflow settings. The default
seed is 0. The generated config records the source candidate and campaign hash.

The Snakemake target rebuilds the executable if needed, runs the three variants,
and produces the comparison automatically. No `advance` command is used. An
external simulator override must point to a rebuilt executable supporting the
new settings. Analysis rejects files missing the saved intervention metadata.

To prepare multiple seeds, another candidate, or another intervention time:

```bash
uv run python scripts/nuclear_catchup.py prepare \
  --candidate screen_005 --seeds 0 1 2 \
  --start 100000 --steps 250000 --save 1000 \
  --output experiments/nuclear_catchup_multiseed.yaml \
  --output-root results/nuclear-catchup/multiseed
```

Use that config with the same Snakemake target. Choose the intervention time
before the hypothesized catch-up event. The normal run must have a reliable AC
direction at that saved time; otherwise analysis stops and asks for another
start time. The preparer does not know the future signal, so this is checked
after simulation. Start and end steps must be multiples of the saving interval.

To reanalyze existing intervention runs without scheduling any simulations:

```bash
uv run python scripts/nuclear_catchup.py analyze experiments/nuclear_catchup.yaml
```

## Longer runs for comparison with video

The provisional S3 time conversion is 80,000 steps per 8-minute movie frame.
The short intervention test is useful for tracking AC reversal, while the
longer comparison runs reach step 740,000 and provide two complete 32-minute
windows after step 100,000. The longer config keeps the normal and half-rate
variants and saves fields every 10,000 steps. Use the scoring exports for
position comparisons.

From the GPU checkout, start with only the seed 1 pair:

```bash
root=results/nuclear-catchup/long-comparison
uv run snakemake --cores 4 --resources simulations=1 \
  --configfile experiments/nuclear_catchup_long_comparison.yaml -- \
  "$root"/catchup_{normal,slow}_seed_1/diagnostics/scoring/frames.csv
```

Copy the two scoring `frames.csv` files back under the same directories.
With the reviewed S3 pair table and its provisional scale settings available
locally, run:

```bash
s3=results/cell-tracking/S3/five-cell-body-pilot/reviewed-pairs
root=results/nuclear-catchup/long-comparison
uv run python scripts/compare_paired_migration.py \
  --movie "$s3/provisional_pairs.csv" \
  --scales "$s3/comparison_provisional/settings.json" \
  --start-step 100000 --cells cell_4 cell_5 \
  --simulation normal "$root/catchup_normal_seed_1/diagnostics/scoring/frames.csv" \
  --simulation half_rate "$root/catchup_slow_seed_1/diagnostics/scoring/frames.csv" \
  --output "$root/comparison-seed-1"
```

This uses the two S3 cells held out of the time calibration. Positive relative
advance means the nucleus gained ground along the cell's net direction in that
window. S3 is blebbistatin-treated. These results test the comparison until
movie and simulation conditions are matched. To run the second pair after
reviewing seed 1, use the same config with the `screening` target. This asks
Snakemake for all four runs and reuses completed outputs.

## Measurements

Reports are under `results/nuclear-catchup/test-01/diagnostics/nuclear_catchup/`:

- `comparison.png`: matched normal/slow/fixed traces for each seed.
- `timeseries.csv`: per-frame geometry, signal and motion measurements.
- `summary.csv`: first observed AC direction reversal, weak-direction frames,
  minimum cap size/clearance, largest nucleus/cell separation and net advances.
- `input_manifest.json`: source paths, sizes/timestamps, settings, shared axes,
  intervention specification and snapshot checks.

The analysis reads saved masks and A/AC arrays in Python, one frame at a time.
These statistics are derivable from ordinary HDF5 output; they are not new
internal C++ telemetry. This version does **not** record per-step AC/IC/FC
removed or reconstructed by nuclear updates, or the amount redistributed by
concentration correction. Such a conservation/redistribution audit would need
separate instrumentation. Existing GIFs cannot recover those numerical fields.

Each seed uses the normal run's AC direction at intervention as a **fixed**
axis for all variants. Changing direction does not relabel the old front:

- Cell and nuclear centroid positions, signed separation, and their projected
  velocities in pixels per 1,000 steps. Positive relative nuclear speed means
  the nucleus advances faster than the cell along the intervention-start axis.
- Front clearance: cell-boundary 98th projection percentile minus nuclear-mask
  98th percentile. This robust longitudinal measure is not a minimum physical
  gap or proof of contact; complex shapes can even give negative projections.
- AC-active cap: cytosolic pixels with AC > 0.1 ahead of the nuclear-front
  percentile. Report pixel count, excess mass above 0.1, fraction of total
  excess mass, and projected cap span. Empty caps have zero area/mass and
  missing span/fraction where undefined, not fabricated contact distances.
- Nearest distance from **any** active AC pixel to the nearest nuclear pixel,
  measured between pixel centers, separately from the longitudinal cap.
- Total active AC area/excess mass, cytosolic and boundary AC maxima, A/AC
  polarity strengths, their alignment, and AC's direction versus the anchor.
  A shrinking cap can coexist with a strong polarity-centroid metric.
- Border contact is flagged and needs inspection; it can confound interpretation.

Reversal time is the first saved post-intervention frame with a reliable AC
direction opposing the anchor (cosine < 0). Weak-direction gaps are counted
separately, and a later opposite direction still counts. This is a sampled
direction reversal, not the precise onset of a biochemical event. No reversal
within 250,000 steps is censored evidence, not proof of indefinite persistence.

Analysis verifies complete expected saved times, matching saved YAML and HDF5
metadata, equality of all configured parameters except nuclear mobility within
each seed, matched initial/intervention snapshots, and a stationary nuclear
mask throughout the fixed variant. It will fail rather than compare mismatched
or incomplete results. FC is not present in existing HDF5 snapshots, so runtime
FC equality is covered by the C++ prefix test, not the exported snapshot check.

## Interpretation

In the current model, expanding nuclear pixels set AC and IC to zero locally
and account for the removed amounts in correction accumulators. The subsequent
correction redistributes those amounts uniformly over the remaining cytosol,
not just into adjacent pixels or the region ahead of the nucleus. FC is cleared
without the same mass correction. Thus preservation of total AC/IC does not
preserve their localized spatial patch. This test changes nuclear movement,
not those redistribution rules.

Evidence consistent with nuclear catch-up would be: relative nuclear advance,
then declining front clearance and active cap, then loss/reversal of AC in the
normal run; reduced or delayed effects in slow/fixed variants would strengthen
the hypothesis. If AC reverses with a fixed nucleus, nuclear advance is not
necessary for that reversal under those conditions. Fixing the nucleus also
changes geometry and signaling history, so it does not isolate one biochemical
reaction or establish that the model has a coding error. Repeat promising
contrasts across seeds. A fixed nucleus cannot validate whole-cell migration.

For playback comparisons, use matched saved-step rates: the old 1,000-step and
screening 5,000-step GIFs both played at 20 fps, producing a fivefold apparent
speed difference even without a change in model dynamics.

## Checks

```bash
uv run python -m unittest discover -s tests -p 'test_nuclear_catchup.py'
cmake --build build --target test_procedural_api
ctest --test-dir build -R ProceduralApi --output-on-failure
```

Python tests use synthetic signals/masks and paired HDF5 data, exercise the
comparison plot and workflow planning, and reject mismatched settings or a
moving fixed nucleus. C++ tests cover legacy defaults, configuration round
trips/validation, output metadata, shared pre-intervention trajectories and
post-intervention freezing with continued signal evolution.
