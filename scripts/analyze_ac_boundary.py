"""Measure AC activity at the cell boundary and compare it with movement.

Run on the machine containing results.h5, for example:
    python scripts/analyze_ac_boundary.py run/cross22
    python scripts/analyze_ac_boundary.py run/cross22/baseline run/cross22/baseline_s2_c_0_20

Requires numpy, h5py, and matplotlib. Streams one frame at a time.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def inner_boundary(cell):
    """Match updateCell(): occupied pixels with an empty in-grid 8-neighbor.

    Out-of-grid neighbors are ignored by the C++ model, hence True padding.
    """
    rows, cols = cell.shape
    padded = np.pad(cell, 1, constant_values=True)
    interior = cell.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                interior &= padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
    return cell & ~interior


def centroid(mask):
    rr, cc = np.nonzero(mask)
    if not len(rr):
        raise ValueError("empty cell or nucleus mask")
    return np.array([rr.mean(), cc.mean()])


def analyze(path, threshold, provenance=None):
    records = []
    digests = {key: hashlib.sha256() for key in ("t", "cell", "nuc", "AC", "A")}

    def fingerprint(key, array):
        digests[key].update(str(array.dtype).encode())
        digests[key].update(str(array.shape).encode())
        digests[key].update(array.tobytes(order="C"))

    with h5py.File(path, "r") as f:
        if provenance is not None:
            metadata = {}
            for key in ("initial_s2", "initial_s2_c", "initial_seed", "initial_diffusion_backend",
                        "configured_num_iters", "initial_save_t"):
                if key in f.attrs:
                    value = f.attrs[key]
                    if isinstance(value, np.generic):
                        value = value.item()
                    metadata[key] = value.decode() if isinstance(value, bytes) else value
            provenance["saved_run_metadata"] = metadata
        for key in ("t", "cell", "nuc", "AC", "A"):
            if key not in f:
                raise ValueError(f"missing dataset {key}")
        steps = np.asarray(f["t"]).reshape(-1)
        fingerprint("t", steps)
        if not len(steps) or not np.all(np.isfinite(steps)) or np.any(np.diff(steps) <= 0):
            raise ValueError("t must contain finite, increasing saved steps")
        shape = f["cell"].shape
        for key in ("cell", "nuc", "AC", "A"):
            ds = f[key]
            # The writer reserves extra spatial frames while a run is open;
            # only frames recorded in t are valid.
            if ds.ndim != 3 or ds.shape[0] < len(steps) or ds.shape[1:] != shape[1:]:
                raise ValueError(f"{key} must have matching grids and at least len(t) frames")
        previous_cell = previous_nuc = None
        previous_cell_mask = previous_nuc_mask = None
        first_cell = first_nuc = None
        for i, step in enumerate(steps):
            cell, nuc = f["cell"][i] != 0, f["nuc"][i] != 0
            boundary = inner_boundary(cell)
            ac, a = f["AC"][i], f["A"][i]
            for key, array in (("cell", cell), ("nuc", nuc), ("AC", ac), ("A", a)):
                fingerprint(key, array)
            if not np.all(np.isfinite(ac[cell])) or not np.all(np.isfinite(a[cell])):
                raise ValueError(f"nonfinite signal at saved frame {i}")
            cp, np_ = centroid(cell), centroid(nuc)
            if i == 0:
                first_cell, first_nuc = cp, np_
            ac_edge, a_edge = ac[boundary], a[boundary]
            active_count = int(np.count_nonzero(ac_edge > threshold))
            delta_step = step - steps[i - 1] if i else np.nan
            record = {
                "step": float(step),
                "boundary_pixels": int(boundary.sum()),
                "AC_boundary_max": float(ac_edge.max()) if ac_edge.size else np.nan,
                "AC_boundary_mean": float(ac_edge.mean()) if ac_edge.size else np.nan,
                "AC_cytosol_max": float(ac[cell & ~nuc].max()) if np.any(cell & ~nuc) else np.nan,
                "A_boundary_max": float(a_edge.max()) if a_edge.size else np.nan,
                "AC_boundary_above_threshold_count": active_count,
                "AC_boundary_above_threshold_fraction": active_count / ac_edge.size if ac_edge.size else np.nan,
                "AC_boundary_excess_sum": float(np.maximum(ac_edge - threshold, 0).sum()),
                "cell_row_displacement_px": float(cp[0] - first_cell[0]),
                "cell_col_displacement_px": float(cp[1] - first_cell[1]),
                "nuc_row_displacement_px": float(np_[0] - first_nuc[0]),
                "nuc_col_displacement_px": float(np_[1] - first_nuc[1]),
                "cell_speed_px_per_1000_steps": float(np.linalg.norm(cp - previous_cell) / delta_step * 1000) if i else np.nan,
                "nuc_speed_px_per_1000_steps": float(np.linalg.norm(np_ - previous_nuc) / delta_step * 1000) if i else np.nan,
                "cell_area_px": int(cell.sum()),
                "nuc_area_px": int(nuc.sum()),
                "cell_changed_pixels": int(np.count_nonzero(cell != previous_cell_mask)) if i else np.nan,
                "nuc_changed_pixels": int(np.count_nonzero(nuc != previous_nuc_mask)) if i else np.nan,
            }
            records.append(record)
            previous_cell, previous_nuc = cp, np_
            previous_cell_mask, previous_nuc_mask = cell, nuc
            if (i + 1) % 50 == 0 or i + 1 == len(steps):
                print(f"  {path.parent.name}: {i + 1}/{len(steps)} frames", flush=True)

    active = np.array([r["AC_boundary_above_threshold_count"] > 0 for r in records])
    valid_boundary = np.array([r["boundary_pixels"] > 0 for r in records])
    last_active = np.flatnonzero(active)
    final_inactive_start = int(last_active[-1] + 1) if last_active.size else 0
    terminal_start = float(steps[final_inactive_start]) if final_inactive_start < len(steps) else None
    summary = {
        "experiment": path.parent.name,
        "frames": len(records),
        "first_step": float(steps[0]),
        "last_step": float(steps[-1]),
        "threshold_strictly_greater_than": threshold,
        "frames_with_no_boundary": int(np.count_nonzero(~valid_boundary)),
        "fraction_of_boundary_frames_with_any_AC_above_threshold": float(active[valid_boundary].mean()) if valid_boundary.any() else np.nan,
        "mean_active_boundary_fraction": float(np.nanmean([r["AC_boundary_above_threshold_fraction"] for r in records])) if valid_boundary.any() else np.nan,
        "last_active_saved_step": float(steps[last_active[-1]]) if last_active.size else None,
        "terminal_inactive_first_saved_step": terminal_start,
        "terminal_inactive_span_steps": float(steps[-1] - terminal_start) if terminal_start is not None else 0,
        "intervals_with_cell_mask_changes": sum(r["cell_changed_pixels"] > 0 for r in records[1:]),
        "intervals_with_nuc_mask_changes": sum(r["nuc_changed_pixels"] > 0 for r in records[1:]),
    }
    if provenance is not None:
        stat = path.stat()
        config_path = path.parent / "config.yaml"
        provenance.update({
            "source_path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "analyzed_dataset_sha256": {k: v.hexdigest() for k, v in digests.items()},
            # A current config cannot establish which settings produced an old file.
            "current_config_yaml_not_proof_of_run_settings": config_path.read_text() if config_path.is_file() else None,
        })
    return records, summary


def write_csv(path, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_run(path, records, threshold, name):
    t = [r["step"] for r in records]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    for key, label in (("AC_boundary_max", "AC boundary maximum"),
                       ("AC_boundary_mean", "AC boundary mean"),
                       ("A_boundary_max", "A boundary maximum")):
        ax.plot(t, [r[key] for r in records], label=label)
    ax.axhline(threshold, color="black", ls="--", label=f"AC cutoff {threshold:g}")
    ax.set(ylabel="Signal concentration", title="Signal strength")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.plot(t, [100 * r["AC_boundary_above_threshold_fraction"] for r in records])
    ax.set(ylabel=f"Boundary pixels with AC > {threshold:g} (%)", ylim=(-2, 102), title="Boundary activity")
    ax = axes[1, 0]
    for prefix, label in (("cell", "Cell"), ("nuc", "Nucleus")):
        ax.plot(t, [r[f"{prefix}_row_displacement_px"] for r in records], label=f"{label}: row")
        ax.plot(t, [r[f"{prefix}_col_displacement_px"] for r in records], ls="--", label=f"{label}: column")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set(ylabel="Centroid displacement (pixels)", title="Motion; positive row is downward")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for prefix, label in (("cell", "Cell"), ("nuc", "Nucleus")):
        ax.plot(t, [r[f"{prefix}_speed_px_per_1000_steps"] for r in records], label=label)
    ax.set(ylabel="Centroid speed (pixels / 1,000 steps)", title="Speed between saved frames")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Simulation step")
    fig.suptitle(name)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    for ax, prefix, label in zip(axes, ("cell", "nuc"), ("Cell", "Nucleus")):
        ax.plot(t, [r[f"{prefix}_changed_pixels"] for r in records])
        ax.set(ylabel="Changed mask pixels", title=f"{label}: differences between saved frames")
    axes[-1].set_xlabel("Simulation step")
    fig.suptitle(name)
    fig.savefig(path.with_name(path.stem + "_mask_changes.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Run folders, parent folders, or results.h5 files")
    parser.add_argument("--output", type=Path, help="Default: FIRST_INPUT/ac_boundary_analysis")
    parser.add_argument("--threshold", type=float, default=0.1, help="Analysis cutoff; model uses 0.1 (does not change model)")
    parser.add_argument("--name", help="Display and output name for a single run")
    args = parser.parse_args()
    if not np.isfinite(args.threshold):
        parser.error("threshold must be finite")
    paths = []
    for source in args.inputs:
        if source.is_file():
            found = [source]
        elif (source / "results.h5").is_file():
            found = [source / "results.h5"]
        else:
            found = sorted(source.glob("*/results.h5"))
        if not found:
            parser.error(f"No results.h5 in {source} or its immediate subdirectories")
        paths.extend(found)
    paths = list(dict.fromkeys(p.resolve() for p in paths))
    if args.name and len(paths) != 1:
        parser.error("--name requires a single run")
    if len({p.parent.name for p in paths}) != len(paths):
        parser.error("Run folder names must be unique; analyze duplicate names separately")
    base = args.inputs[0].parent if args.inputs[0].is_file() else args.inputs[0]
    output = args.output or base / "ac_boundary_analysis"
    output.mkdir(parents=True, exist_ok=True)
    all_records, summaries, sources, seen_measurements = {}, [], [], {}
    for path in paths:
        print(f"Reading {path}", flush=True)
        name = args.name or path.parent.name
        provenance = {"experiment": name}
        try:
            records, summary = analyze(path, args.threshold, provenance)
        except (ValueError, OSError) as exc:
            parser.error(f"{path}: {exc}")
        summary["experiment"] = name
        metadata = provenance["saved_run_metadata"]
        print(f"  Saved run metadata: {metadata or 'unavailable in this older results file'}", flush=True)
        for filename in ("anim.gif", "fig1.png", "nuc_evol.png"):
            artifact = path.parent / filename
            if artifact.is_file() and artifact.stat().st_mtime_ns < provenance["mtime_ns"]:
                print(f"WARNING: {artifact} is older than results.h5; it may show a previous run.", flush=True)
        measurement_hash = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        provenance["measurements_sha256"] = measurement_hash
        if measurement_hash in seen_measurements:
            print(f"WARNING: {name} and {seen_measurements[measurement_hash]} have identical measurements. "
                  "Check input_manifest.json and the source results.h5 files.", flush=True)
        seen_measurements[measurement_hash] = name
        sources.append(provenance)
        write_csv(output / f"{name}_timeseries.csv", records)
        plot_run(output / f"{name}.png", records, args.threshold, name)
        all_records[name] = records
        summaries.append(summary)
    write_csv(output / "summary.csv", summaries)
    (output / "input_manifest.json").write_text(json.dumps({
        "threshold": args.threshold,
        "fingerprint_scope": "Saved t frames and analyzed cell/nuc/A/AC arrays; masks normalized to booleans. Not a whole-file HDF5 hash.",
        "sources": sources,
    }, indent=2) + "\n")
    if len(all_records) > 1:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
        for name, records in all_records.items():
            t = [r["step"] for r in records]
            axes[0].plot(t, [r["AC_boundary_max"] for r in records], label=name)
            axes[1].plot(t, [100 * r["AC_boundary_above_threshold_fraction"] for r in records], label=name)
        axes[0].axhline(args.threshold, color="black", ls="--", label="AC cutoff")
        axes[0].set_ylabel("Maximum boundary AC")
        axes[1].set(ylabel=f"Boundary with AC > {args.threshold:g} (%)", xlabel="Simulation step", ylim=(-2, 102))
        for ax in axes:
            ax.legend(fontsize=8)
        fig.savefig(output / "comparison.png", dpi=160)
        plt.close(fig)
    print(f"Saved plots and CSVs to {output}")
    print("These are saved-frame measurements, not a reconstruction of dynF.")
    print("Above-cutoff boundary AC is necessary for a source; geometry and reachability also matter.")
    print("AC cutoff statistics do not indicate that the simulation stopped. See mask changes and centroid motion.")


if __name__ == "__main__":
    main()
