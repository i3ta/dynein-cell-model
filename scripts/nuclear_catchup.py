"""Prepare and analyze a matched nuclear-mobility intervention experiment."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import yaml

from analyze_polarity_edges import polarity
from score_migration import write_csv


VARIANTS = {"normal": 1.0, "slow": 0.5, "fixed": 0.0}


def prepare(campaign_path, destination, output_root, candidate="screen_005",
            seeds=(0,), steps=250000, start=100000, save=1000):
    if (not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds)
            or save <= 0 or not 0 < start < steps or start % save or steps % save):
        raise ValueError("Require distinct nonnegative seeds and 0 < start < steps, both multiples of save")
    campaign = json.loads(Path(campaign_path).read_text())
    base = campaign["candidates"][candidate]
    config = copy.deepcopy(campaign["workflow"])
    config.pop("existing_results", None)
    config["output_root"] = str(output_root)
    names = []
    for seed in seeds:
        for variant, mobility in VARIANTS.items():
            name = f"catchup_{variant}_seed_{seed}"
            config["runs"][name] = {**base, "seed": seed, "num_iters": steps,
                                    "save_t": save, "nuc_mobility": mobility,
                                    "nuc_mobility_start": start}
            names.append(name)
    config["nuclear_test"] = dict(runs=names, start_step=start, ac_threshold=0.1,
                                  min_strength=0.05, edge_quantile=0.02,
                                  source_candidate=candidate,
                                  campaign_path=str(Path(campaign_path).resolve()),
                                  campaign_sha256=hashlib.sha256(Path(campaign_path).read_bytes()).hexdigest())
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as out:
        out.write("# Nuclear catch-up intervention; run the nuclear_catchup target.\n")
        yaml.safe_dump(config, out, sort_keys=False)
    return config


def features(cell, nuc, a, ac, axis, threshold, strength, quantile):
    """A fixed intervention-start axis prevents flips from relabeling the cap.

    Surface positions are robust projection percentiles, not a contact test.
    Exact nearest active-pixel-to-nucleus distance is also reported separately.
    """
    if (not cell.any() or not nuc.any() or np.any(nuc & ~cell)
            or not np.isfinite(a[cell]).all() or not np.isfinite(ac[cell]).all()):
        raise ValueError("Invalid geometry or nonfinite concentrations")
    cytosol = cell & ~nuc
    boundary = cell & ~binary_erosion(cell, structure=np.ones((3, 3)), border_value=1)
    cp = np.column_stack(np.nonzero(cell)).astype(float)
    np_ = np.column_stack(np.nonzero(nuc)).astype(float)
    cell_center, nuc_center = cp.mean(axis=0), np_.mean(axis=0)
    nuclear_front = float(np.quantile(np_ @ axis, 1 - quantile))
    leading_edge = float(np.quantile(np.column_stack(np.nonzero(boundary)) @ axis, 1 - quantile))
    active = cytosol & (ac > threshold)
    active_points = np.column_stack(np.nonzero(active))
    ahead = active_points @ axis > nuclear_front
    cap = active_points[ahead]
    excess = np.maximum(ac[active] - threshold, 0)
    cap_excess = excess[ahead]
    total = float(excess.sum())
    cap_mass = float(cap_excess.sum())
    ac_axis, ac_strength = polarity(ac, cytosol, threshold, strength)
    a_axis, a_strength = polarity(a, cell, 0, strength)
    direction = float(ac_axis @ axis) if np.isfinite(ac_axis).all() else np.nan
    # Distance transform gives center-to-center pixel distance to the nearest
    # nuclear pixel; zero active pixels is missing, not zero separation.
    nearest = float(distance_transform_edt(~nuc)[active].min()) if len(active_points) else np.nan
    return dict(cell_position_px=float(cell_center @ axis), nuc_position_px=float(nuc_center @ axis),
                nuc_cell_offset_px=float((nuc_center - cell_center) @ axis),
                nuc_cell_separation_px=float(np.linalg.norm(nuc_center - cell_center)),
                cell_front_px=leading_edge, nuc_front_px=nuclear_front,
                front_clearance_px=leading_edge - nuclear_front,
                active_pixels=int(len(active_points)), ac_excess_mass=total,
                front_active_pixels=int(len(cap)), front_excess_mass=cap_mass,
                front_mass_fraction=cap_mass / total if total > 0 else np.nan,
                front_active_span_px=float(np.quantile(cap @ axis, 1 - quantile) - nuclear_front) if len(cap) else np.nan,
                active_nucleus_nearest_px=nearest,
                boundary_ac_max=float(ac[boundary & cytosol].max()) if np.any(boundary & cytosol) else np.nan,
                ac_max=float(ac[cytosol].max()) if cytosol.any() else np.nan,
                A_strength=a_strength, AC_strength=ac_strength,
                AC_direction_cosine=direction,
                A_AC_alignment=float(a_axis @ ac_axis),
                touches_border=bool(cell[0].any() or cell[-1].any() or cell[:, 0].any() or cell[:, -1].any()))


def analyze(config, output):
    """Read complete HDF5 runs; never launch simulations or modify raw data."""
    spec = config["nuclear_test"]
    names, start = spec["runs"], spec["start_step"]
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected distinct nuclear_test runs")
    groups = {}
    for name in names:
        settings = config["runs"][name]
        groups.setdefault(settings["seed"], []).append(name)
    records, summaries, manifests = [], [], {}
    for seed, members in groups.items():
        normal = [n for n in members if config["runs"][n]["nuc_mobility"] == 1]
        if len(normal) != 1 or len(members) != 3 or {config["runs"][n]["nuc_mobility"] for n in members} != set(VARIANTS.values()):
            raise ValueError("Each seed requires exactly normal, slow, and fixed variants")
        reference_settings = {k: v for k, v in config["runs"][normal[0]].items() if k != "nuc_mobility"}
        snapshots = {}
        reference_path = Path(config["output_root"]) / normal[0] / "results.h5"
        with h5py.File(reference_path, "r") as f:
            t = np.asarray(f["t"][:])
            if start not in t:
                raise ValueError("Intervention start must be saved")
            anchor_index = int(np.flatnonzero(t == start)[0])
            anchor_cell, anchor_nuc = f["cell"][anchor_index] != 0, f["nuc"][anchor_index] != 0
            axis, _ = polarity(f["AC"][anchor_index], anchor_cell & ~anchor_nuc,
                               spec["ac_threshold"], spec["min_strength"])
            if not np.isfinite(axis).all():
                raise ValueError(f"Seed {seed}: weak AC direction at intervention; choose another saved start step")
            # Match initial and intervention snapshots. Intermediate equality
            # follows the identical seed/config/code path; RNG behavior is
            # separately tested in the C++ intervention tests.
            for i in (0, anchor_index):
                snapshots[i] = {k: f[k][i] for k in ("cell", "nuc", "A", "AC", "I", "IC", "F", "adh", "k0_adh")}
        for name in members:
            settings = config["runs"][name]
            if {k: v for k, v in settings.items() if k != "nuc_mobility"} != reference_settings:
                raise ValueError(f"Uncontrolled parameter difference: {name}")
            if settings["nuc_mobility_start"] != start:
                raise ValueError("Inconsistent intervention start")
            run_dir = Path(config["output_root"]) / name
            if yaml.safe_load((run_dir / "config.yaml").read_text()) != settings:
                raise ValueError(f"Saved YAML mismatch: {name}")
            path = run_dir / "results.h5"
            rows = []
            with h5py.File(path, "r") as f:
                expected = np.arange(0, settings["num_iters"] + 1, settings["save_t"])
                times = np.asarray(f["t"][:])
                if not np.array_equal(times, expected):
                    raise ValueError(f"Incomplete saved times: {name}")
                for key, value in dict(initial_nuc_mobility=settings["nuc_mobility"],
                                       initial_nuc_mobility_start=start, initial_seed=seed,
                                       configured_num_iters=settings["num_iters"], initial_save_t=settings["save_t"],
                                       initial_s2=settings["s2"], initial_s2_c=settings["s2_c"],
                                       initial_diffusion_backend=settings.get("diffusion_backend", "eigen")).items():
                    actual = f.attrs.get(key)
                    if isinstance(actual, bytes):
                        actual = actual.decode()
                    if actual != value:
                        raise ValueError(f"Saved metadata mismatch: {name}: {key}; rebuild the simulator")
                shape = f["cell"].shape
                for key in ("cell", "nuc", "A", "AC"):
                    if f[key].ndim != 3 or f[key].shape[0] < len(times) or f[key].shape[1:] != shape[1:]:
                        raise ValueError(f"Invalid grid/frame dimensions: {name}: {key}")
                for index, fields in snapshots.items():
                    for key, values in fields.items():
                        if not np.array_equal(f[key][index], values):
                            raise ValueError(f"Unmatched pre-intervention snapshot: {name}: {key}")
                for index in np.flatnonzero(times >= start):
                    cell, nuc = f["cell"][index] != 0, f["nuc"][index] != 0
                    if settings["nuc_mobility"] == 0 and not np.array_equal(nuc, anchor_nuc):
                        raise ValueError(f"Fixed nucleus moved: {name} at step {times[index]}")
                    row = dict(run=name, seed=seed, mobility=settings["nuc_mobility"], step=int(times[index]),
                               **features(cell, nuc, f["A"][index], f["AC"][index], axis,
                                          spec["ac_threshold"], spec["min_strength"], spec["edge_quantile"]))
                    row["cell_speed"] = row["nuc_speed"] = row["relative_nuc_speed"] = np.nan
                    if rows:
                        factor = 1000 / (row["step"] - rows[-1]["step"])
                        for key in ("cell", "nuc"):
                            row[f"{key}_speed"] = (row[f"{key}_position_px"] - rows[-1][f"{key}_position_px"]) * factor
                        row["relative_nuc_speed"] = row["nuc_speed"] - row["cell_speed"]
                    rows.append(row)
            first_reversal = next((r["step"] for r in rows if r["AC_direction_cosine"] < 0), None)
            weak = [r for r in rows if not np.isfinite(r["AC_direction_cosine"])]
            summaries.append(dict(run=name, seed=seed, mobility=settings["nuc_mobility"],
                                  first_opposite_AC_step=first_reversal,
                                  weak_AC_frames=len(weak), frames=len(rows),
                                  min_front_clearance_px=min(r["front_clearance_px"] for r in rows),
                                  min_front_active_pixels=min(r["front_active_pixels"] for r in rows),
                                  max_nuc_cell_separation_px=max(r["nuc_cell_separation_px"] for r in rows),
                                  cell_advance_px=rows[-1]["cell_position_px"] - rows[0]["cell_position_px"],
                                  nuc_advance_px=rows[-1]["nuc_position_px"] - rows[0]["nuc_position_px"],
                                  border_contact=any(r["touches_border"] for r in rows)))
            stat = path.stat()
            manifests[name] = dict(source=str(path.resolve()), size_bytes=stat.st_size,
                                   mtime_ns=stat.st_mtime_ns, axis=axis.tolist(),
                                   matched_snapshot_steps=[0, start], settings=settings)
            records.extend(rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timeseries.csv", records)
    write_csv(output / "summary.csv", summaries)
    (output / "input_manifest.json").write_text(json.dumps(dict(analysis_version=1, specification=spec, sources=manifests), indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(len(groups), 4, figsize=(17, 4 * len(groups)), squeeze=False, constrained_layout=True)
    for i, seed in enumerate(groups):
        for name in groups[seed]:
            rows = [r for r in records if r["run"] == name]
            label = next(k for k, v in VARIANTS.items() if v == rows[0]["mobility"])
            for ax, (key, title) in zip(axes[i], [("nuc_cell_offset_px", "Nucleus minus cell (px)"),
                                                  ("front_clearance_px", "Cell-front minus nucleus-front (px)"),
                                                  ("front_active_pixels", "AC > 0.1 pixels ahead of nucleus"),
                                                  ("AC_direction_cosine", "AC direction vs intervention start")]):
                ax.plot([r["step"] for r in rows], [r[key] for r in rows], label=label)
                ax.set(title=f"Seed {seed}: {title}", xlabel="Step")
                ax.axvline(start, color="0.6", ls=":")
        axes[i, 0].legend()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("prepare")
    init.add_argument("--campaign", type=Path, default=Path("results/migration-screen/pilot-01/campaign.json"))
    init.add_argument("--output", type=Path, default=Path("experiments/nuclear_catchup.yaml"))
    init.add_argument("--output-root", default="results/nuclear-catchup/test-01")
    init.add_argument("--candidate", default="screen_005")
    init.add_argument("--seeds", type=int, nargs="+", default=[0])
    init.add_argument("--steps", type=int, default=250000)
    init.add_argument("--start", type=int, default=100000)
    init.add_argument("--save", type=int, default=1000)
    inspect = commands.add_parser("analyze")
    inspect.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.campaign, args.output, args.output_root, args.candidate,
                    args.seeds, args.steps, args.start, args.save)
            print(f"Prepared {args.output}; no simulations launched.")
            print(f"uv run snakemake --cores 4 nuclear_catchup --resources simulations=1 --configfile {args.output}")
        else:
            config = yaml.safe_load(args.config.read_text())
            rows = analyze(config, Path(config["output_root"]) / "diagnostics/nuclear_catchup")
            print(json.dumps(rows, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
