# Cell migration model handoff

Updated 29 November 2026. The objective is to extend an oscillatory cell model
toward sustained migration on crossed collagen tracks. Current simulations
show substantial nuclear excursions and reversals, with weaker and less
persistent whole-cell translation. Changing AC feedback altered the dynamics
but has not established sustained migration. The staged parameter screen is
now complete; a controlled nuclear catch-up intervention is prepared next.

## Research objective and constraints

The experimental reference is Tagay et al., *Dynein-Powered Cell Locomotion
Guides Metastasis of Breast Cancer*, 2023,
[doi:10.1002/advs.202302229](https://pmc.ncbi.nlm.nih.gov/articles/PMC10625109/).
The simulated environment contains two families of 1 µm-wide collagen lanes,
15 µm apart, crossing at 22 degrees. The paper describes adhesions along
dendritic protrusions and cytoskeletal transmission of dynein-generated
forces; the computational implementation is not a complete reconstruction of
that mechanical system.

Success means coordinated leading-edge advance, trailing-edge retraction,
and cell/nucleus progression over successive time windows. A large final
displacement after an initial pause or a single excursion is insufficient.

The user prefers testing and understanding existing mechanisms before adding
new ones. A proposal to impose a persistent polarity direction was discussed
and set aside: it would introduce a new mechanism and could create directed
motion by construction. No such persistence mechanism was implemented.

## Current experiment and model settings

The active intermediate-feedback trial is `baseline_s2_c_0_10`:

| Parameter | Value |
| --- | ---: |
| `s2` | 0.2 |
| `s2_c` | 0.1 |
| `adh_sigma` | 5 pixels |
| `adh_num` | 50 |
| `adh_frac` | 0.03 |
| `adh_t` | 200 steps |
| `adh_basal` | 0.3 |
| `act_slope` | 0.03 |
| `dyn_basal` | 0.9 |
| `k_nuc` | 4 |
| `seed` | 0 |
| `num_iters` | 500,000 |
| `save_t` | 1,000 steps |

Use [cross22.yaml](cross22.yaml) for current run definitions and the saved
HDF5 attributes to establish what a completed run actually used. Some older
documentation in `run/cross22/` describes earlier settings. Editing a YAML
after a simulation does not change that simulation's results.

The shared source inputs are in `run/other-experiments/2_5m-nuc/`. The workflow
copies the starting masks, applies overrides, generates the collagen mask,
and runs a new simulation in a temporary staging directory. Validated outputs
are then published to the requested results folder. It does not copy another
trial's simulated trajectory.

## Signal and morphology relationships

Relevant code is in [diffusion.cpp](../src/dynein_cell_model/diffusion.cpp),
[morphology.cpp](../src/dynein_cell_model/morphology.cpp), and
[dynein_field.cpp](../src/dynein_cell_model/dynein_field.cpp).

- `A` influences cell-edge protrusion and retraction. Its basal activation
  coefficient is the adhesion-dependent `k0Adh` field.
- `AC` evolves in the cytosol, excluding the nucleus. Its basal activation
  uses uniform `k0`, and it contributes to the nuclear dynein field.
- `s2` controls feedback from `F` onto `A`; `s2_c` controls feedback from `FC`
  onto `AC`. `eps` controls the response timescale of both feedback fields.
- The dynein calculation uses cell-boundary sources with strict `AC > 0.1`,
  weighting their excess above 0.1 and their cytosolic path distance before
  aggregation, smoothing, and clamping. Above-cutoff pixel counts alone do
  not measure force or directional asymmetry.
- Nuclear protrusion favors higher dynein field; nuclear retraction favors
  lower field. The code therefore has a directional bias, but no explicit
  persistent common front for `A` and `AC`.
- Adhesion placement/turnover in these runs is not explicitly biased toward
  releasing the rear. At 50 sites, `int(50 * 0.03)` relocates one site per
  200 steps. The earlier 0.06 trial relocates three, rather than two.

Matching `s2_c` to `s2` matches feedback coefficients only. The fields still
have different domains and activation rules, so their responses need not
align.

## Verified results and interpretation

All full runs below have 500,000 steps and seed 0. The 0.05 and 0.2 references
were analyzed before the CUDA pipeline change; the 0.1 run is verified CUDA
execution. These are descriptive single-run results, not a replicated
parameter ranking or a controlled CPU-versus-GPU comparison.

| `s2_c` | Cell net displacement | Nucleus net displacement | Main observation |
| --- | ---: | ---: | --- |
| 0.05 | 185 px | 255 px | Long initial nuclear pause, late excursion, then reversal |
| 0.10 | 75 px | 122 px | Initial pause, forward excursion, then reversal past the start |
| 0.20 | 6.2 px | 12.7 px | Early excursion and return; later AC activity weakens substantially |

For `s2_c: 0.2`, maximum boundary AC falls from roughly 0.6 to roughly 0.105
around step 113,000. It does not become entirely subthreshold. The earlier
claim based on rendered images that AC fell below 0.1 was corrected by raw
measurements. Both cell and nucleus masks continue changing throughout.

For the CUDA `s2_c: 0.1` run:

- Cell directionality is 0.069; nucleus directionality is 0.207. Directionality
  is net displacement divided by the sampled centroid path length.
- The nucleus reaches approximately +154 px along the initial direction at
  step 341,000, then ends at approximately -122 px. The cell ends at -75 px.
- AC remains strongly active for much of the run, with a weaker interval
  around 343,000–384,000, followed by recovery.
- A and AC directions oppose each other in 55% of frames where both proxies
  exceed the default direction-strength cutoff. The disagreement is about
  49% at a stricter 0.1 cutoff and 37% at 0.2, so the percentage is sensitive
  to which directions are considered reliable.
- AC's longitudinal direction changes around steps 29,000, 238,000, and
  343,000. The summary's zero count of consecutive-frame turns over 90 degrees
  does not imply no reversals: reversals can pass through weak-direction gaps.

The moving-polarity analysis separates two phases. Values are average pixels
per 1,000 steps, projected along each interval's starting AC direction:

| Steps | Cell advance | Nucleus advance | Trailing-edge advance |
| --- | ---: | ---: | ---: |
| 240,000–335,000 | +0.35 | +1.65 | -0.57 |
| 390,000–500,000 | +1.17 | +2.23 | +1.41 |

The nucleus outpaces the cell, and the trailing edge initially extends
backward during the forward excursion. Later the trailing edge advances,
so permanent rear pinning is not established. Front/rear adhesion-site
disappearance fractions are broadly similar, roughly 9–10% per saved
interval. These measurements do not establish the cause of the reversals
or prove a coding error.

Earlier variants changed `act_slope`, `adh_frac`, their combination, and
`dyn_basal`. None demonstrated sustained coordinated migration. The
`dyn_basal: 0.5` run was only 100,000 steps and showed an initial movement
followed by a nuclear plateau; it should not be compared as a full-duration
replicate.

## Resolved results provenance issue

At one point both named full-run exports contained identical analyzed arrays
for `cell`, `nuc`, `A`, and `AC`, despite different current YAML files. They
were distinct file paths/inodes. The exact origin of the duplication was not
established. An earlier edit had temporarily set all cross22 configs to 0.2,
so running both under that setting was one plausible explanation.

The new 0.2 run reproduced the duplicated trajectory, while the verified
0.05 rerun reproduced the original baseline trajectory. Two 10-step smoke
runs subsequently confirmed the complete YAML-to-Kokkos-to-HDF5 path:
initial fields matched, recorded coefficients differed, and AC differed
starting at step 1. Current code does not ignore `s2_c`.

Additional distinctions to preserve:

- Weak AC or low centroid speed is not a stopped simulation. Shapes can
  change with little centroid displacement.
- Directly rerunning `run_model` replaces `results.h5` but leaves existing
  GIFs and PNGs untouched. An old animation can therefore disagree with
  freshly analyzed results.
- The earlier hard-coded `s2C = 0.05` was replaced by a configurable `s2_c`
  in both backends. Old configs default to 0.05; experiment defaults currently
  specify 0.2. C++ changes require rebuilding the executable.
- New HDF5 files save initial feedback strengths, backend, seed, saving
  interval, and configured iteration count. The runner prints paths/settings.
  Metadata is not retroactively available in older files.

## Latest adhesion radius discussion

`adh_sigma` sets Gaussian influence width, not a hard contact radius. At
distance three times sigma, an isolated Gaussian contribution is about 1.1%
of its peak. The provisional image scale is 56 µm / 501 px, approximately
0.112 µm/px; this is an image-based estimate, not an established physical
calibration of the reaction-diffusion parameter `dx`.

| `adh_sigma` | Approximate sigma | Approximate three-sigma distance |
| --- | ---: | ---: |
| 5 px, current | 0.56 µm | 1.68 µm |
| 10 px, proposed | 1.12 µm | 3.35 µm |
| 20 px, possible later sensitivity test | 2.24 µm | 6.71 µm |

The Gaussian contributions from all adhesions are summed and normalized.
Increasing sigma changes overlap and the spatial pattern, not simply an
independent physical footprint for each adhesion. In the current code it:

1. Broadens the area where protrusion is favored.
2. Broadens inhibition of retraction, including at the rear.
3. Changes the spatial activation of A through `k0Adh`; it does not directly
   modify AC activation.

This may improve spatial guidance or retain opposing protrusions and hinder
retraction. It does not introduce explicit mechanical pulling of the entire
cell. Adhesion footprint and cytoskeletal influence distance should not be
equated. Experimental work also finds that adhesion size alone does not
reliably determine transmitted force:
[Stricker et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3123981/).

An implementation detail to investigate: adhesion pixels are explicitly
assigned `k0Adh = k0 = 0.1`, while the isolated-adhesion limit with current
`k0_scalar: 10` gives about 0.89 at an adjacent pixel. This follows from
`0.01 + 0.9 * exp(-r² / (2 sigma²))` away from the occupied site. Actual
multi-adhesion values depend on overlap. Treat this as an activation-halo
property to inspect, not a confirmed bug to silently change.

The proposed next simulation is **`adh_sigma: 10`, with `s2_c: 0.1` and all
other settings fixed**. It has not yet been registered or run. Compare against
the existing sigma-5 CUDA run. Evaluate coordinated edge/cell/nucleus motion
and reversals, rather than protrusion length or final displacement alone.

## Analysis scripts and data locations

The latest exported results are under
`results/cross22-cuda/baseline_s2_c_0_10/`. Full HDF5 files are normally kept
on the SSH server; exported CSVs, plots, manifests, and logs have been synced
locally. Each full HDF5 file is approximately 12.2 GB. Earlier reference
exports are in `run/cross22/ac_boundary_analysis/` and
`run/cross22/diagnostics/`.

| Script | Purpose |
| --- | --- |
| `scripts/anim_cell_batched.py` | Cell/nucleus, A, and AC animation |
| `scripts/gen_fig1_batched.py` | Selected snapshots |
| `scripts/visualize_nuc_evolution_batched.py` | Central-column cell/nucleus space-time image; can miss lateral motion |
| `scripts/plot_cross22_diagnostics.py` | Centroids, initial-axis polarity projections, sampled edge/adhesion changes |
| `scripts/analyze_ac_boundary.py` | Boundary AC amplitude, above-cutoff fraction, mask changes, provenance |
| `scripts/analyze_polarity_edges.py` | Current A/AC directions, leading/trailing edges, nucleus and adhesion changes |

The polarity script streams frames. Directions are signal-centroid offsets
relative to each signal domain's geometric center; AC uses excess above 0.1.
Uniform fields are not assigned directions. Its default reliability cutoff
is offset/RMS-radius >= 0.05, an analysis choice rather than a model parameter.

Interval motion uses the starting axis and origin for both frames, preventing
polarity flips from appearing as physical edge translation. Edge positions
use 2nd/98th boundary-projection percentiles; `--edge-quantile 0` includes
extreme tips. Plot traces have a five-frame moving mean; CSVs are unsmoothed.
Adhesion disappearance compares occupied sites at endpoints and does not
track identities or all detachments. No traction forces are reconstructed.

Four targeted Python tests cover translation, uniform signals, polarity
flips/site classification, and smoothing across gaps/flips. A synthetic
Snakemake integration check generated all analysis outputs without simulation.
Relevant C++ tests verified feedback sensitivity, backend agreement, config
round trips/defaults, legacy diffusion compatibility, and output metadata.

## Migration scoring and staged screening

A scoring and screening pipeline is now implemented. See
[migration_screening.md](migration_screening.md) for the score formula,
limitations, output files, and complete commands. The proposed search is
[migration_screen.yaml](migration_screen.yaml); its ranges are exploratory,
not experimentally fitted priors. `pilot-01` has completed all three stages;
exported scoring diagnostics are available locally. At 500k steps,
`screen_005` ranks highest (4.53 versus reference 1.80) but still has repeated
reversals and only 28% coordinated windows. The early leader `screen_017`
falls below reference at full duration. No setting demonstrated sustained
coordinated migration.

- `scripts/score_migration.py` streams saved cell/nucleus masks, measures
  front/rear and centroid motion over fixed windows, and reports coordination,
  directionality, pauses, reversals, and morphology. A 0–100 heuristic score
  combines coordinated-window fraction, capped projected cell speed, and
  whole-span directionality. It does not use A/AC polarity or physical units.
- `scripts/screen_migration.py init` freezes candidate configurations and
  prepares stage YAMLs. `advance` verifies completed results, ranks candidates,
  and prepares the next stage with top scores, random exploration, and an
  independently retained reference. These commands never launch simulations.
- The Snakemake `screening` target runs only a generated stage's candidates
  and scores. Example stages are 50k, 200k, and 500k steps; later stages restart
  from the original masks. They do not resume saved HDF5 files.
- The proposed screen saves every 5,000 steps. This reduces full-field output
  volume but is not a summary-only simulator mode. Compare scores at matched
  cadence and settings. Initial low motion is not a safe rejection criterion;
  check truncated full-run scores before trusting early rankings.

Six synthetic tests cover behavior and staged integration, including real
Snakemake analysis-only execution and next-stage planning without GPU runs.

## Controlled nuclear catch-up intervention

See [nuclear_catchup.md](nuclear_catchup.md) and
`scripts/nuclear_catchup.py`. The ready config is `nuclear_catchup.yaml`.
The test uses the exact `screen_005` parameters with a shared seed and normal
evolution to step 100k, then compares normal, half-rate acceptance and fixed
nuclear geometry until step 250k, saving every 1k steps. The full experiment
has not been launched. The default intervention multiplier is 1, preserving
existing behavior; C++ changes require rebuilding.

Nuclear expansion removes AC/IC locally and redistributes their net removed
amount uniformly across cytosol in the later correction. It does not push the
signal into adjacent front pixels; FC is cleared without that correction.
The postprocessing test measures front cap area/mass, nuclear/front clearance,
relative motion, signal direction and reversals from HDF5. It does not add
internal per-step concentration-redistribution telemetry. Same-seed variants
match before intervention but their stochastic paths diverge afterward.

## Workflow and commands

Run from `/home/aaronhung/projects/dynein-cell-model` on the GPU server.
Python dependencies are managed by `uv`; use `uv sync --locked` after syncing
the repository. The workflow is [workflow/Snakefile](../workflow/Snakefile).
CUDA overrides are in [cross22-cuda.yaml](cross22-cuda.yaml), with
`build-cross22-cuda/` and `results/cross22-cuda/`. CUDA runs reaction-diffusion;
other model steps and HDF5 output still use the CPU.

```bash
# Validate the CUDA pipeline with the registered short runs.
uv run snakemake --cores 4 smoke --resources simulations=1 \
  --configfile experiments/cross22-cuda.yaml

# Select a full run by output file; the folder need not exist.
uv run snakemake --cores 4 \
  results/cross22-cuda/baseline_s2_c_0_10/results.h5 \
  --resources simulations=1 --configfile experiments/cross22-cuda.yaml

# Request figures and diagnostics by their output paths.
uv run snakemake --cores 4 \
  results/cross22-cuda/baseline_s2_c_0_10/figures/{fig1.png,nuc_evol.png,anim.gif} \
  results/cross22-cuda/baseline_s2_c_0_10/diagnostics/{movement,ac_boundary,polarity}/summary.csv \
  --resources simulations=1 --configfile experiments/cross22-cuda.yaml
```

Add `--dry-run` before launching a costly run. Path targets must be declared
output files; a bare folder is not a target. Use generic rules and run entries
in the experiment YAML, rather than adding a dedicated rule per trial.

To guarantee analysis only against existing files:

```bash
uv run snakemake --cores 1 \
  results/cross22-cuda/baseline_s2_c_0_10/diagnostics/polarity/summary.csv \
  --configfile experiments/cross22-cuda.yaml \
  --config existing_results=results/cross22-cuda output_root=results/cross22-cuda
```

Normal workflow mode may schedule simulations when dependencies require them.
Import mode suppresses builds/simulations. Reusing the original CPU reference
folder named `baseline` requires mapping it to `baseline_s2_c_0_05` through
`existing_run_names` when using the generic reference names.

## Suggested division of work

- **Adhesion-field analysis:** reconstruct the existing `adhF` and `k0Adh`
  fields for frozen saved adhesion layouts at sigma 5, 10, and optionally 20.
  Quantify boundary coverage and activation halos using the actual summed
  normalization, then inspect the occupied-site activation discontinuity.
- **Controlled simulation:** register the sigma-10 variant, preserve the
  sigma-5 CUDA reference, verify saved settings, and evaluate the same motion
  and polarity diagnostics. Add seeds if a promising effect needs confirmation.
- **Model interpretation:** establish which A/AC differences and adhesion
  effects are intentional in the original equations. Check the relationship
  to the paper's cytoskeletal force transmission before proposing a new
  alignment or persistence mechanism.

Keep simulation settings/version/backend and generated figures tied to the
same results file. Preserve the verified references and inspect the working
tree before editing: it contains ongoing workflow and CUDA changes.
