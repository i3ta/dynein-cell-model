# dynein-cell-model

## Dependencies

### System Packages (Required)

Install these before building:

**Ubuntu/Debian:**

```bash
sudo apt update
sudo apt install -y libopencv-dev libhdf5-dev
```

**macOS (Homebrew):**

```bash
brew install opencv hdf5
```

### Finding HDF5 Paths (macOS)

If CMake can't find HDF5 automatically, you may need to specify the paths:

```bash
# Find HDF5 paths
brew --prefix hdf5
# Example output: /opt/homebrew/opt/hdf5

# Find the cmake config directory
ls /opt/homebrew/opt/hdf5/lib/cmake/
# Example output: hdf5-1.14.6
```

Then configure with:

```bash
mkdir build && cd build
cmake .. -DHDF5_DIR=/opt/homebrew/opt/hdf5/lib/cmake/hdf5-1.14.6
cmake --build . -j4
```

### Build

```bash
# Create build directory
mkdir build && cd build

# Configure (uses FetchContent for most dependencies)
cmake ..

# Build
cmake --build . -j4
```

### Optional: OpenMP (for parallelization)

OpenMP is auto-detected. On Linux with GCC, it will be enabled automatically.

**macOS:** OpenMP requires GCC (not Clang). To enable:

```bash
brew install gcc
export CC=/opt/homebrew/bin/gcc-15
export CXX=/opt/homebrew/bin/g++-15
cmake ..
```

**Linux:** Install GCC if not present:

```bash
sudo apt install build-essential
```

## Quick Start

```bash
# After building
./build/examples/run_model <run-directory>
# Deprecated parity run:
./build/examples/run_model_dep <run-directory>
```

## Cross22 simulations and figures

From the repository root, use uv to create `.venv` and install the locked
Python 3.12 dependencies for Snakemake, the scripts, and the notebooks.

```bash
uv sync --locked
```

Use `uv run python scripts/<script>.py` for standalone scripts or
`uv run jupyter lab` for the notebooks.

The default target runs two 10-step simulations and writes movement diagnostics
and a comparison to `results/cross22/comparisons/smoke/`. CMake builds the
Kokkos-enabled runner in `build-cross22/` using the system dependencies above.
This build uses `-DBUILD_TESTING=OFF`, so GoogleTest is optional for simulations.

```bash
uv run snakemake --cores 4 --resources simulations=1
```

To use an executable you already built, add
`--config simulator=build-kokkos-cxx20/examples/run_model`. For a managed build
with additional CMake options, set `build_dir` and `cmake_args` in an override
YAML file and pass it with `--configfile`.

Preview the full experiment before launching it. You can also request a single
output by path:

```bash
uv run snakemake -n --cores 4 cross22_figures
uv run snakemake --cores 4 cross22_figures --resources simulations=1
uv run snakemake --cores 4 results/cross22/baseline_s2_c_0_20/figures/fig1.png
uv run snakemake --cores 4 results/cross22/baseline_s2_c_0_20/figures/anim.gif
```

Run the intermediate feedback trial (`s2_c: 0.1`, 500,000 steps) by requesting
its results file:

```bash
uv run snakemake --cores 4 results/cross22/baseline_s2_c_0_10/results.h5 --resources simulations=1
```

See [the trial guide](experiments/s2_c_0_10/README.md) for a dry run and figure
targets. Each registered run uses the same rules; select it by its output path.

`cross22_figures` produces static snapshots, nucleus evolution, movement and
AC-boundary diagnostics, and the named movement comparisons. Animations are
generated on request. Edit [the experiment YAML](experiments/cross22.yaml) to
add variants or change a comparison's membership. Each generated run includes
the exact `config.yaml`, `env.png`, and a `simulation.log`. Changes to a
plotting script refresh the figures that use it. Changes to simulation inputs
can rerun the affected simulations.
Full simulations can use substantial time and disk space. When replacing a
previous run, Snakemake keeps a temporary backup until the new run succeeds.

### Run on an NVIDIA RTX 4070 Ti

On the Linux GPU host, make sure the CUDA toolkit's `nvcc` is on `PATH`.
The CUDA configuration enables the existing Kokkos diffusion kernels for
Ada compute capability 8.9 and uses its own build and results directories.

```bash
uv run snakemake --cores 4 smoke --resources simulations=1 \
  --configfile experiments/cross22-cuda.yaml
grep -F 'Kokkos execution space: Cuda' results/cross22-cuda/smoke_*/simulation.log
```

After both smoke runs pass, use `cross22_figures` in place of `smoke` to run
the full experiment. Kokkos runs reaction-diffusion on the GPU. Other model
steps and HDF5 output still run on the CPU.

### Analyze edges relative to changing polarity

Analyze an existing results file directly without scheduling a simulation:

```bash
uv run python scripts/analyze_polarity_edges.py results/cross22-cuda/baseline_s2_c_0_10
```

This writes to that run's `diagnostics/polarity/` folder. Outputs are
`polarity.png`, `edges_A.png`, `edges_AC.png`, an unsmoothed `timeseries.csv`,
`summary.csv`, and an `input_manifest.json` recording settings and source
metadata. The script streams one frame at a time and does not modify HDF5.

The same outputs are available through the generic Snakemake `polarity_edges`
rule. To guarantee analysis only for existing CUDA results, use import mode:

```bash
uv run snakemake --cores 1 \
  results/cross22-cuda/baseline_s2_c_0_10/diagnostics/polarity/summary.csv \
  --configfile experiments/cross22-cuda.yaml \
  --config existing_results=results/cross22-cuda output_root=results/cross22-cuda
```

In normal workflow mode, requesting this output will schedule its simulation
if required. It is also included in `cross22_figures`.

The analysis estimates two independent directions: A's concentration centroid
relative to the cell's geometric centroid, and AC's above-0.1 concentration
centroid relative to the cytosol's geometric centroid. Subtracting each
domain's own center avoids assigning polarity to a uniform signal simply
because the nucleus is off center. Directions with offset/RMS-radius below
0.05 are omitted; this is an analysis choice, adjustable with `--min-strength`.
These directions are signal proxies, not reconstructed force directions.

For motion and site changes, each interval uses its starting direction and
cell center for both frames. A polarity reversal therefore cannot by itself
produce apparent edge translation. Positive trailing-edge advance means the
rear moves forward. Positive leading-edge advance means the front moves
forward. Compare both with cell and nucleus advance to distinguish coordinated
translation from extension or internal nuclear shuttling.

The geometry panel uses the current frame's direction and should not be read
as a movement trace. Edges use the 2nd and 98th percentiles of boundary
projections to reduce sensitivity to isolated tips; `--edge-quantile 0` uses
the extreme tips. Plot traces use a 5-frame moving mean (`--window`); CSVs are
unsmoothed. Front/rear adhesion losses are disappearing occupied sites divided
by occupied sites at interval start. They cannot count all detachments or
track adhesion identities between saved frames. Results cannot establish rear
anchoring or a missing force by themselves.

### Monitor a running simulation

Run `uv run snakesee watch` from the repository root in a second terminal.
After the simulator starts reporting progress, Snakesee shows its live
percentage and uses it to refine the running job's ETA. Estimates for pending
jobs still use timing history, so smoke runs are a poor baseline for full runs.

### Plot existing results

Set `existing_results` to a directory containing one subdirectory per run.
Each run needs `results.h5`. Snapshots and GIFs also need the matching
`env.png`. Include `config.yaml` if available for the AC-boundary provenance
report. This mode reads the supplied files directly and writes to
`results/cross22-imported/`.

```bash
uv run snakemake --cores 4 results/cross22-imported/baseline_s2_c_0_20/figures/fig1.png \
  --config existing_results=/path/to/cross22
uv run snakemake --cores 4 results/cross22-imported/comparisons/feedback/comparison.png \
  --config existing_results=/path/to/cross22
```

If a source folder uses a different name, map it in an override YAML. For
example, once you have verified the source named `baseline` used `s2_c: 0.05`:

```yaml
existing_results: /path/to/cross22
existing_run_names:
  baseline_s2_c_0_05: baseline
```

Pass that file with `--configfile`. A missing source file is reported during
planning, and this mode does not schedule a build or simulation.

## Migration scoring and staged parameter screening

See [the scoring and screening guide](experiments/migration_screening.md) for
the score definition, output interpretation, short-horizon checks, and complete
campaign commands. The pipeline streams saved masks, ranks coordinated
cell/nucleus/front/rear motion, and prepares progressively longer runs while
retaining a baseline and randomly selected exploratory candidates.

```bash
uv run python scripts/score_migration.py /path/to/run
uv run python scripts/screen_migration.py init \
  experiments/migration_screen.yaml results/migration-screen/pilot-01
```

Initialization prepares a reproducible experiment; it does not launch runs.
The proposed search bounds and 0–100 ranking are heuristics, not fitted
experimental parameters. Later stages restart from the original masks.

## Testing

For the controlled normal/slower/fixed nucleus experiment, see
[the nuclear catch-up test](experiments/nuclear_catchup.md). It includes setup,
run commands and diagnostics for active-front compression and reversals.

The C++ tests require GoogleTest and nlohmann/json. CMake enables the tests by
default for manual builds. Use `-DBUILD_TESTING=OFF` to build only the model
and examples.

```bash
# Run tests
cd build && ctest
```

## Project Structure

- `src/dynein_cell_model/` - Main cell model library
- `examples/` - Example executables
- `scripts/` - Python analysis scripts
- `cmake/` - CMake configuration files
- `run/cross22/` - Cross22 experiment inputs and previously generated figures
- `run/other-experiments/` - Other model runs and fitting data

## C++ API

The model uses mutable `CellState` data with free functions. Load masks,
initialize the state, optionally attach an output file, and run it:

```cpp
auto cell = dynein_cell_model::matrixFromMask("cell.png", {255, 255, 255});
auto nuc = dynein_cell_model::matrixFromMask("cell.png", {127, 127, 127});
auto state = dynein_cell_model::initializeState(config, cell, nuc, env);
dynein_cell_model::initializeAdhesions(state);
dynein_cell_model::setOutput(state, "results.h5"); // optional
dynein_cell_model::simulateSteps(state, 1000);
```

`step`, `simulateSteps`, and `simulate` run without output attached. Call
`saveState` only after `setOutput`; `OutputWriter` finalizes HDF5 datasets when
the state is destroyed or its output is replaced. Use external profiling tools
such as `perf` for timing.
