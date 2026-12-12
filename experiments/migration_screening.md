# Migration scoring and staged screening

This pipeline searches existing model parameters for coordinated cell migration.
It provides a reproducible heuristic ranking, **not an experimental fit or proof
of the mechanism**. No new polarity or persistence mechanism is added.

The starting search specification is `experiments/migration_screen.yaml`.
Its ranges and scoring thresholds are proposed exploration settings, not
measured biological priors. Review them before spending GPU time.

## Score an existing trajectory

Run commands from the repository root on the machine containing the HDF5 file:

```bash
uv run python scripts/score_migration.py \
  results/cross22-cuda/baseline_s2_c_0_10
```

The scorer reads only `t`, `cell`, and `nuc`, one pair of masks at a time.
It neither launches simulations nor modifies HDF5. Extra reserved HDF5 frames
beyond the length of `t` are ignored. Empty masks, nonfinite masks, invalid
dimensions, nonincreasing times, and a nucleus outside its cell are errors.

Outputs default to `RUN/diagnostics/scoring/`:

| File | Contents |
| --- | --- |
| `summary.csv` | Score, eligibility, coordinated fraction, persistence, reversals, pauses, morphology |
| `windows.csv` | Actual cell/nucleus and front/rear velocities for each complete window |
| `frames.csv` | Centroids, edges, area, length, elongation, nucleus offset, border contact |
| `input_manifest.json` | Source path/size/modification time, saved HDF5 metadata, scoring options/version, horizon |

All speeds are **pixels per 1,000 model steps**. No conversion to experimental
minutes or micrometers is assumed. No A/AC signal direction is required.

### Window geometry and coordination

The default laboratory axis is 11 degrees from increasing row toward increasing
column, the bisector of the current vertical and 22-degree collagen families.
Use `--axis-degrees 0` for the vertical family. This is a fixed analysis axis,
not a model polarity. Substantial transverse migration will be undervalued;
inspect centroids and choose an appropriate common axis before comparing runs.

Defaults are 10,000-step, nonoverlapping windows, no burn-in, and 2nd/98th
percentiles of the 8-neighbor cell boundary for edge positions. Each window
chooses its forward sign from the cell centroid displacement along the fixed
axis. Both endpoint edges use that same axis and sign. A signal flip therefore
cannot create apparent motion. Both directions along a track receive equal
credit.

A window is coordinated only when **all four** projected velocities exceed or
equal `min_speed` (default 0.1): cell centroid, nucleus centroid, front edge,
and rear edge. Extension with a stationary rear and nuclear shuttling inside
a stationary cell receive no coordinated credit. This endpoint criterion can
miss motion within a window, so inspect sensitivity to window length.

### Ranking formula

```text
C = fraction of complete windows that are coordinated
P = mean over all complete windows of min(cell projected speed / target_speed, 1)
D = cell net Euclidean displacement / sampled Euclidean centroid path length
score = 100 * C * P * D
```

`target_speed` defaults to 1 pixel per 1,000 steps. The score ranges from 0 to
100; a stationary cell has D = 0. D uses every saved centroid within the scored
span, not just window endpoints. It penalizes return excursions even if every
individual window looks coordinated. Scores depend on sampling cadence and
window length; compare runs with identical analysis settings and `save_t`.

Morphology is reported separately and does not enter the formula. Length is
the edge percentile span along the analysis axis; elongation is the square
root of the ratio of cell coordinate covariance eigenvalues. Nucleus offset
is Euclidean centroid separation. These are descriptive measurements, not
traction or cytoskeletal force estimates.

`longest_coordinated_windows` resets on a pause, coordination failure, or
change of motion direction. `reversals` counts changes in the sign of moving
windows, bridging paused windows. It measures projected movement reversals,
not changes in molecular polarity. `paused_fraction` uses the cell velocity
threshold alone.

At least two complete windows are required by default. A cell touching any
image border during the scored span is also ineligible. Ineligible runs have
a blank score, not zero. Trailing partial windows are omitted and their length
is reported. Burn-in, horizon, and every complete window endpoint must be
saved steps; no interpolation is performed.

### Check short-horizon reliability before aggressive screening

Score the same completed trajectory at multiple horizons, using separate
output directories so that the reports are retained:

```bash
uv run python scripts/score_migration.py /path/to/run \
  --horizon 50000 --output /tmp/run-score-50k
uv run python scripts/score_migration.py /path/to/run \
  --horizon 200000 --output /tmp/run-score-200k
uv run python scripts/score_migration.py /path/to/run \
  --horizon 500000 --output /tmp/run-score-500k
```

Repeat across available full runs; compare rankings, delayed movers, and late
reversals. An early high score does not establish long-term success, and an
early zero does not rule it out. The current few single-seed references cannot
establish predictive accuracy. If early and late rankings disagree, increase
the first-stage duration and exploration quota rather than trusting the score.

## Prepare and execute a campaign

```bash
uv run python scripts/screen_migration.py init \
  experiments/migration_screen.yaml results/migration-screen/pilot-01
```

Initialization writes `campaign.json` and `stage_00.yaml`, and prints the next
command. It does **not** launch a simulation. A campaign directory must be new.
The manifest freezes complete candidate settings and hashes the initial masks,
source configuration, model sources, runner, and screening/scoring code.

The example draws 24 Latin-hypercube samples across adhesion width, adhesion
basal effect, AC feedback, and feedback timescale. Continuous ranges can use
`log: true`; integer parameters must use explicit `choices`. For adhesion
turnover, use fractions corresponding to desired effective relocation counts,
accounting for `int(adh_num * adh_frac)` truncation. Bounds are not inferred
from the data. `design_seed` controls reproducible sampling and exploratory
promotions; `fixed.seed` controls the simulation itself.

The baseline is an additional, separate `screen_reference` candidate. It uses
sigma 5, `s2_c: 0.1`, and the other reference settings in the specification.
It is freshly simulated at the campaign's cadence, not substituted with an
older result. Every stage keeps it outside the promotion quotas.

Preview, then run only the first stage's simulations and score outputs:

```bash
uv run snakemake --cores 4 screening --dry-run --resources simulations=1 \
  --configfile results/migration-screen/pilot-01/stage_00.yaml
uv run snakemake --cores 4 screening --resources simulations=1 \
  --configfile results/migration-screen/pilot-01/stage_00.yaml
```

The generated config uses the existing generic simulation rules and separate
result folders for every stage. The `screening` target requests only listed
candidates and their scores, not inherited comparisons, smoke runs, or figures.
The default workflow target remains smoke; explicitly request `screening`.
GPU concurrency remains one unless you deliberately change the resource limit.

When all outputs exist, rank and prepare the next stage:

```bash
uv run python scripts/screen_migration.py advance \
  results/migration-screen/pilot-01 --stage 0
```

`advance` checks every candidate before ranking: complete expected saved times,
matching full run YAML, HDF5 seed/backend/feedback/horizon/cadence metadata,
and unchanged hashed starting inputs/source code. Missing or inconsistent
results stop advancement rather than being silently omitted. HDF5 does not
currently record every parameter, so the matching YAML remains part of
provenance; metadata alone cannot prove every runtime setting.

It recomputes scores from HDF5, writes `stage_00_ranking.csv`, records source
manifests and promotion reasons in `stage_00_selection.json`, and emits
`stage_01.yaml`. Ranking is descending score among eligible runs, with candidate
name as the deterministic tie breaker. Promotion takes the configured `top`
candidates, then `explore` uniformly sampled remaining eligible candidates,
plus the reference. Zero-score runs remain eligible for exploration. Border
contact and insufficient windows do not. Too few eligible candidates stops
promotion and leaves a ranking to inspect. Generated stage files are never
overwritten; use a new campaign for revised settings.

Repeat the printed run command with `stage_01.yaml`, then advance `--stage 1`.
Repeat for `stage_02.yaml`, then advance `--stage 2` to write the final ranking.
The last stage does not emit another stage file.

The example runs 25 candidates at 50k steps, 9 at 200k, and 5 at 500k: 5.55
million simulated steps total, versus 12.5 million for all 25 at full duration.
This is a step budget, **not a measured runtime speedup**. Later stages restart
from the original masks; no checkpoint/resume is implemented. Exploratory
promotions reduce selection bias but do not guarantee discovery of late movers.

## Limits and follow-up validation

- `save_t: 5000` saves five times fewer frames than the current 1,000-step
  reference cadence. Dynamics and timesteps are unchanged. The writer still
  saves all existing fields; summary-only simulation output is not implemented.
- Morphological details, events between saved frames, and short reversals can
  be missed. Check a finalist at finer output cadence and inspect edge plots.
- Final rankings are single-seed screening results. Repeat finalists and the
  baseline at additional simulation seeds, with matched settings and duration,
  before claiming improvement. Create new campaign directories with changed
  `fixed.seed`; parameter samples remain reproducible if `design_seed` stays fixed.
- For exact finalist-only replication, score explicitly registered YAML runs
  using the generic workflow `diagnostics/scoring/summary.csv` target rather
  than repeating the full search.
- There is no experimental likelihood, automated video segmentation, Bayesian
  optimization, complete restart checkpoint, or automatic physical calibration
  in this implementation. Those can build on these observable scores later.

Run the synthetic behavioral and workflow checks with:

```bash
uv run python -m unittest discover -s tests -p 'test_migration_screen.py'
```

Tests cover translation, pure extension, nuclear shuttling, reversal across a
pause, early-horizon leakage, invalid masks, border contact, short windows,
candidate generation, promotion/exploration, metadata mismatch, and real
Snakemake analysis-only execution plus next-stage planning. They do not launch
the C++ simulator or require a GPU.
