# Intermediate AC feedback trial

This trial tests `s2_c: 0.1`, between the verified 0.05 and 0.2 reference runs.
The settings are registered as `baseline_s2_c_0_10` in
[`../cross22.yaml`](../cross22.yaml). It uses the existing baseline input masks,
the generated 22-degree collagen tracks, `seed: 0`, 500,000 steps, and a saving
interval of 1,000 steps. All other settings come from the shared base config.

On the SSH server, from the repository root:

```bash
cd /home/aaronhung/projects/dynein-cell-model
uv sync --locked
uv run snakemake --dry-run --cores 4 results/cross22/baseline_s2_c_0_10/results.h5 --resources simulations=1
uv run snakemake --cores 4 results/cross22/baseline_s2_c_0_10/results.h5 --resources simulations=1
```

Snakemake builds the runner and creates `results/cross22/baseline_s2_c_0_10/`
with `results.h5`, the generated config/environment, and a simulation log.
This requests only this trial's simulation. For the simulation plus its
animation, snapshots, and both diagnostics, request the output files together:

```bash
uv run snakemake --cores 4 --resources simulations=1 -- \
  results/cross22/baseline_s2_c_0_10/figures/anim.gif \
  results/cross22/baseline_s2_c_0_10/figures/fig1.png \
  results/cross22/baseline_s2_c_0_10/figures/nuc_evol.png \
  results/cross22/baseline_s2_c_0_10/diagnostics/movement/summary.csv \
  results/cross22/baseline_s2_c_0_10/diagnostics/ac_boundary/summary.csv
```

Snakemake schedules the simulation if needed, followed by the requested
figures and diagnostics. It reuses existing outputs when they are up to date.
Use the same output-path pattern for other runs registered in `cross22.yaml`.
Target a specific file, since the run folder itself is not a declared output.

For the CUDA pipeline on the GPU server, use the CUDA output root and config:

```bash
uv run snakemake --cores 4 results/cross22-cuda/baseline_s2_c_0_10/results.h5 \
  --resources simulations=1 --configfile experiments/cross22-cuda.yaml
```

Use `results/cross22-cuda/baseline_s2_c_0_10/` for figure and diagnostic targets
too, with the same CUDA config option. The output folder need not exist.
The workflow creates it, stages the shared base masks/config, applies the
trial overrides, generates the crossed collagen environment, and runs the
simulator. It publishes the new results after validation; it does not copy
another trial's `results.h5`.

To use an existing, rebuilt Kokkos runner instead of the managed CMake build,
add `--config simulator=build/examples/run_model` to the Snakemake command,
before `--` if present.

Inspect the saved `initial_s2_c` value in
`diagnostics/ac_boundary/input_manifest.json` and compare boundary AC activity,
polarity reversals, and coordinated cell/nucleus movement with the references.
The first and final centroid positions alone do not establish continuous migration.

Once all three reference/trial results are available under `results/cross22/`,
generate the movement comparison with:

```bash
uv run snakemake --cores 4 results/cross22/comparisons/feedback/comparison.png --resources simulations=1
```

That command will schedule any missing reference simulations. To compare
previous results elsewhere without rerunning them, use the workflow's
`existing_results` mode described in the repository README. Map the original
`baseline` folder to `baseline_s2_c_0_05` when needed.
