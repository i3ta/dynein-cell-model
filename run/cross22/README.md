# Crossed collagen experiment

Five matched runs test individual parameter changes and their combination.
Each run has the same starting cell, initial signal masks, collagen pattern,
and `seed: 0`.

The configs now explicitly set `s2_c: 0.2`, matching `s2: 0.2`. This controls
FC feedback on AC in both the Eigen and Kokkos diffusion backends. Configs that
omit `s2_c` retain the previous hard-coded value of 0.05. Previously generated
animations and diagnostics used 0.05 and have not been regenerated for this
change; new simulation results are needed to evaluate 0.2.

| Run | Change from baseline | Steps |
| --- | --- | ---: |
| `baseline` | Parameters from `run/other-experiments/2_5m-nuc`, with `s2_c: 0.2` | 500,000 |
| `act_slope_0_20` | `act_slope: 0.03` → `0.2` | 500,000 |
| `adh_frac_0_06` | `adh_frac: 0.03` → `0.06` | 500,000 |
| `act_slope_0_20_adh_frac_0_06` | Both changes above | 500,000 |
| `dyn_basal_0_50` | `dyn_basal: 0.9` → `0.5` | 100,000 |

The collagen mask has two sets of straight lanes crossing at 22°. The first
set is vertical and passes through the starting cell. The second is rotated
22° from vertical. Lanes are 1 µm wide with a 15 µm perpendicular pitch,
using an approximate scale of 56 µm / 501 pixels = 0.112 µm/pixel. The
56 µm control-cell length and collagen dimensions come from Tagay et al.,
*Advanced Science* (2023), doi:10.1002/advs.202302229.

Regenerate the run directories in a fresh checkout, before simulation outputs
are present, with:

```bash
uv run python scripts/create_cross22_experiments.py
```

Run each directory with `build/examples/run_model run/cross22/<run-name>`
after building with the configured Kokkos diffusion backend. Full runs use
the step counts above and can take substantial time and disk space. A one-step
smoke run completed with the current Kokkos build; it took about 12 seconds
for that step on this machine, so plan full runs on suitable compute resources.
The runner starts from the initial masks and truncates an existing `results.h5`
when launched again; changing `num_iters` does not resume an earlier run.

## Plot movement and polarity

On the machine containing the `results.h5` files, run from the repository root:

```bash
uv run python scripts/plot_cross22_diagnostics.py run/cross22
```

This reads all experiment subdirectories that contain `results.h5` and writes
`run/cross22/diagnostics/`. It creates one PNG and time-series CSV per run,
`comparison.png`, and `summary.csv`. You can also pass one experiment directory
to analyze only that run. The script needs NumPy, h5py, and Matplotlib.

Positive "forward" displacement means movement toward the initial `AC`
polarization. A negative `AC` projection means that signal has switched to the
other side of the cell. Directionality is net centroid displacement divided by
the path length between saved frames (1 is straight, 0 is return to start).
The `dynF` field and accepted protrusion/retraction events are not saved, so
the edge-loss plot compares saved masks and can miss motion between frames.

## Check whether AC drops below the dynein source cutoff

Run on the machine with the raw results, from the repository root:

```bash
uv run python scripts/analyze_ac_boundary.py run/cross22/baseline run/cross22/baseline_s2_c_0_20 --output run/cross22/ac_boundary_analysis
```

Alternatively, pass `run/cross22` to analyze all available result files. The
script streams one frame at a time and saves a PNG and time-series CSV per
experiment, plus `summary.csv` and a comparison PNG when multiple runs exist.
It requires NumPy, h5py, and Matplotlib and works without a graphical display.

The boundary matches the model's inner cell outline: cell pixels with an empty
neighbor among the eight surrounding grid pixels, ignoring out-of-grid
neighbors. The analysis uses the model's strict `AC > 0.1` cutoff. Plots show
boundary AC maximum and mean, boundary A maximum, the percentage of boundary
pixels above the cutoff, and cell/nucleus centroid displacement and speed.
CSVs also include the maximum cytosolic AC and the summed excess boundary AC
above the cutoff. That sum is a signal measure, not the computed dynein force.

The summary reports the last saved frame with any above-cutoff boundary AC and
the beginning of any final sequence of inactive saved frames. Missing values
are blank. These times are limited by the saving interval: activity between
frames is unknown. Boundary activity is necessary to supply AC sources to the
dynein calculation; geometry and reachability still determine the resulting
field. Centroid speeds measure net movement between saved frames and can miss
faster back-and-forth movement. The optional `--threshold` changes only the
analysis cutoff, not the simulation.

The script also saves `input_manifest.json` with absolute source paths, file
sizes, timestamps, device/inode identifiers, and SHA-256 fingerprints of the
analyzed datasets. It warns when runs produce identical measurements. These
fingerprints cover saved `t`, `cell`, `nuc`, `A`, and `AC` arrays, with masks
normalized to booleans; they are not whole-file HDF5 checksums. The manifest
includes the current YAML for reference, which may differ from the settings
used when an existing results file was generated.

New `run_model` builds print the input/output paths and effective feedback
settings on launch. The HDF5 writer saves the initial feedback strengths,
backend, seed, saving interval, and configured step count as file attributes.
The analysis includes those saved settings in its manifest when present.
Older files have no such attributes, so their original settings cannot be
established from a subsequently edited YAML.

Rerunning a simulation replaces `results.h5` but does not regenerate existing
GIFs or figures. The analysis warns about those artifacts if they are older
than the results file. Regenerate them before comparing visual and numerical
results from a rerun. Transferred file timestamps alone cannot establish
which run an artifact came from.

Each experiment also gets a `*_mask_changes.png` figure showing the number of
cell and nucleus pixels that differ between saved frames. Nonzero changes
can reveal ongoing shape updates even when a centroid barely moves. Zero
changes still cannot exclude activity between saved frames. The summary's
`terminal_inactive_*` fields refer only to the absence of above-cutoff boundary
AC, not a stopped simulation or a frozen cell.

## Check the executable with two short runs

`smoke_s2_c_0_05` and `smoke_s2_c_0_20` contain copies of the baseline input
images and config. Both use `num_iters: 10`, `save_t: 1`, and `seed: 0`; the
only difference between them is `s2_c: 0.05` versus `s2_c: 0.2`. From the
repository root on the server, after rebuilding, run:

```bash
./build/examples/run_model run/cross22/smoke_s2_c_0_05 && ./build/examples/run_model run/cross22/smoke_s2_c_0_20
```

These runs check that the YAML values reach the compiled solver and saved
output. They are too short to evaluate migration behavior. Each should produce
11 frames, including the initial state; inspect the HDF5 `initial_s2_c`
attributes and the AC datasets to verify the parameter difference.
