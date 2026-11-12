"""Plot movement and polarity from one or more saved cell-model experiments.

Usage from the repository root:
    python scripts/plot_cross22_diagnostics.py run/cross22
    python scripts/plot_cross22_diagnostics.py run/cross22/baseline

Requires numpy, h5py, and matplotlib. Reads one HDF5 frame at a time.
"""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REQUIRED = ("t", "cell", "nuc", "A", "AC", "adh")


def centroid(mask, row_grid, col_grid):
    rr, cc = np.nonzero(mask)
    if len(rr) == 0:
        return np.array([np.nan, np.nan])
    return np.array([rr.mean(), cc.mean()])


def signal_offset(signal, cell_mask, center, row_grid, col_grid):
    weights = np.maximum(signal, 0) * cell_mask
    total = np.sum(weights)
    if total <= 0 or not np.all(np.isfinite(center)):
        return np.array([np.nan, np.nan])
    return np.array(
        [np.sum(weights * row_grid) / total, np.sum(weights * col_grid) / total]
    ) - center


def directionality(positions):
    valid = positions[np.all(np.isfinite(positions), axis=1)]
    if len(valid) < 2:
        return np.nan
    path = np.linalg.norm(np.diff(valid, axis=0), axis=1).sum()
    return np.linalg.norm(valid[-1] - valid[0]) / path if path > 0 else np.nan


def analyze(path):
    with h5py.File(path, "r") as f:
        missing = [key for key in REQUIRED if key not in f]
        if missing:
            raise ValueError(f"{path}: missing datasets {', '.join(missing)}")
        shape = f["cell"].shape
        if len(shape) != 3:
            raise ValueError(f"{path}: cell must have shape (frames, rows, cols)")
        if any(f[key].shape != shape for key in REQUIRED[1:]):
            raise ValueError(f"{path}: spatial datasets must have matching shapes")
        frames, rows, cols = shape
        if frames == 0:
            raise ValueError(f"{path}: no saved frames")
        if f["t"].shape != (frames,):
            raise ValueError(f"{path}: t length must match frame count")

        row_grid = np.arange(rows, dtype=float)[:, None]
        col_grid = np.arange(cols, dtype=float)[None, :]
        records = []
        previous_cell = None
        previous_adh = None
        previous_center = None
        reference = None
        for i in range(frames):
            cell = f["cell"][i] != 0
            nuc = f["nuc"][i] != 0
            adh = f["adh"][i] != 0
            cell_center = centroid(cell, row_grid, col_grid)
            nuc_center = centroid(nuc, row_grid, col_grid)
            a_offset = signal_offset(f["A"][i], cell, cell_center, row_grid, col_grid)
            ac_offset = signal_offset(f["AC"][i], cell, cell_center, row_grid, col_grid)
            norm = np.linalg.norm(ac_offset)
            if reference is None and norm > 1e-8:
                reference = ac_offset / norm
            if reference is not None and np.all(np.isfinite(cell_center)):
                front = ((row_grid - cell_center[0]) * reference[0]
                         + (col_grid - cell_center[1]) * reference[1]) >= 0
                front_adh = int(np.count_nonzero(adh & front))
                rear_adh = int(np.count_nonzero(adh & ~front))
            else:
                front_adh = rear_adh = 0
            if previous_cell is not None and reference is not None:
                lost = previous_cell & ~cell
                adh_disappeared = previous_adh & ~adh
                previous_front = ((row_grid - previous_center[0]) * reference[0]
                                  + (col_grid - previous_center[1]) * reference[1]) >= 0
                front_lost = int(np.count_nonzero(lost & previous_front))
                rear_lost = int(np.count_nonzero(lost & ~previous_front))
                front_adh_disappeared = int(np.count_nonzero(adh_disappeared & previous_front))
                rear_adh_disappeared = int(np.count_nonzero(adh_disappeared & ~previous_front))
            else:
                front_lost = rear_lost = 0
                front_adh_disappeared = rear_adh_disappeared = 0
            records.append(
                {
                    "step": int(f["t"][i]),
                    "cell_row": cell_center[0],
                    "cell_col": cell_center[1],
                    "nuc_row": nuc_center[0],
                    "nuc_col": nuc_center[1],
                    "A_row_offset": a_offset[0],
                    "A_col_offset": a_offset[1],
                    "AC_row_offset": ac_offset[0],
                    "AC_col_offset": ac_offset[1],
                    "adh_count": int(np.count_nonzero(adh)),
                    "front_adh": front_adh,
                    "rear_adh": rear_adh,
                    "front_adh_disappeared": front_adh_disappeared,
                    "rear_adh_disappeared": rear_adh_disappeared,
                    "front_lost_pixels": front_lost,
                    "rear_lost_pixels": rear_lost,
                    "lost_pixels": int(np.count_nonzero(previous_cell & ~cell))
                    if previous_cell is not None
                    else 0,
                }
            )
            previous_cell = cell
            previous_adh = adh
            previous_center = cell_center
            if (i + 1) % 50 == 0 or i + 1 == frames:
                print(f"  {path.parent.name}: {i + 1}/{frames} frames", flush=True)

    # Use the first nonzero AC offset as the reference migration direction.
    # The first saved AC field is deliberately polarized in these experiments.
    if reference is None:
        reference = np.array([np.nan, np.nan])

    first_cell = np.array([records[0]["cell_row"], records[0]["cell_col"]])
    first_nuc = np.array([records[0]["nuc_row"], records[0]["nuc_col"]])
    for r in records:
        cell_pos = np.array([r["cell_row"], r["cell_col"]])
        nuc_pos = np.array([r["nuc_row"], r["nuc_col"]])
        r["cell_forward_px"] = float(np.dot(cell_pos - first_cell, reference))
        r["nuc_forward_px"] = float(np.dot(nuc_pos - first_nuc, reference))
        r["A_forward_offset_px"] = float(
            np.dot([r["A_row_offset"], r["A_col_offset"]], reference)
        )
        r["AC_forward_offset_px"] = float(
            np.dot([r["AC_row_offset"], r["AC_col_offset"]], reference)
        )

    cell_positions = np.array([[r["cell_row"], r["cell_col"]] for r in records])
    nuc_positions = np.array([[r["nuc_row"], r["nuc_col"]] for r in records])
    summary = {
        "experiment": path.parent.name,
        "frames": len(records),
        "last_step": records[-1]["step"],
        "cell_net_px": float(np.linalg.norm(cell_positions[-1] - cell_positions[0])),
        "nuc_net_px": float(np.linalg.norm(nuc_positions[-1] - nuc_positions[0])),
        "cell_directionality": directionality(cell_positions),
        "nuc_directionality": directionality(nuc_positions),
        "cell_forward_px": records[-1]["cell_forward_px"],
        "nuc_forward_px": records[-1]["nuc_forward_px"],
    }
    return records, summary


def write_csv(path, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_run(path, records, summary):
    t = np.array([r["step"] for r in records])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    for key, label in (("cell_forward_px", "Cell"), ("nuc_forward_px", "Nucleus")):
        ax.plot(t, [r[key] for r in records], label=label)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set(ylabel="Displacement along initial AC direction (pixels)", title="Forward movement")
    ax.legend()

    ax = axes[0, 1]
    for key, label in (("A_forward_offset_px", "A"), ("AC_forward_offset_px", "AC")):
        ax.plot(t, [r[key] for r in records], label=label)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set(ylabel="Signal centroid ahead of cell centroid (pixels)", title="Polarity projection")
    ax.legend()

    ax = axes[1, 0]
    for prefix, label in (("cell", "Cell"), ("nuc", "Nucleus")):
        xy = np.array([[r[f"{prefix}_col"], r[f"{prefix}_row"]] for r in records])
        ax.plot(xy[:, 0] - xy[0, 0], -(xy[:, 1] - xy[0, 1]), label=label)
        ax.scatter(xy[0, 0] - xy[0, 0], 0, marker="o", s=20)
        ax.scatter(xy[-1, 0] - xy[0, 0], -(xy[-1, 1] - xy[0, 1]), marker="x", s=50)
    ax.set(xlabel="Column displacement (pixels)", ylabel="Upward displacement (pixels)", title="Centroid tracks; o start, x end")
    ax.axis("equal")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t, [r["rear_lost_pixels"] for r in records], label="Rear pixels lost")
    ax.plot(t, [r["front_lost_pixels"] for r in records], label="Front pixels lost")
    ax.set(ylabel="Pixels since previous saved frame", title="Edge loss and adhesion changes")
    ax2 = ax.twinx()
    ax2.plot(t, [r["rear_adh_disappeared"] for r in records], color="tab:green", alpha=0.6, label="Rear adhesion sites lost")
    ax2.plot(t, [r["front_adh_disappeared"] for r in records], color="tab:red", alpha=0.6, label="Front adhesion sites lost")
    ax2.set_ylabel("Sites absent at next saved frame")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines])
    for ax in axes.flat:
        if ax is not axes[1, 0]:
            ax.set_xlabel("Simulation step")
    fig.suptitle(
        f"{summary['experiment']} | nucleus net {summary['nuc_net_px']:.1f} px, "
        f"directionality {summary['nuc_directionality']:.2f}"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(path, all_records):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for name, records in all_records.items():
        t = [r["step"] for r in records]
        axes[0].plot(t, [r["nuc_forward_px"] for r in records], label=name)
        axes[1].plot(t, [r["AC_forward_offset_px"] for r in records], label=name)
    for ax in axes:
        ax.axhline(0, color="0.7", lw=0.8)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Nucleus displacement along initial AC (pixels)")
    axes[1].set_ylabel("AC offset along initial direction (pixels)")
    axes[1].set_xlabel("Simulation step")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Experiment directory or parent directory")
    parser.add_argument("--output", type=Path, help="Output directory (default: INPUT/diagnostics)")
    parser.add_argument("--name", help="Display and output name for a single run")
    args = parser.parse_args()
    if (args.input / "results.h5").is_file():
        paths = [args.input / "results.h5"]
    else:
        paths = sorted(args.input.glob("*/results.h5"))
    if not paths:
        parser.error(f"No results.h5 found in {args.input} or its immediate subdirectories")
    if args.name and len(paths) != 1:
        parser.error("--name requires a single run")
    output = args.output or args.input / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    all_records = {}
    summaries = []
    for path in paths:
        print(f"Reading {path}", flush=True)
        records, summary = analyze(path)
        if not records:
            print(f"Skipping empty file: {path}")
            continue
        name = args.name or path.parent.name
        summary["experiment"] = name
        all_records[name] = records
        summaries.append(summary)
        write_csv(output / f"{name}_timeseries.csv", records)
        plot_run(output / f"{name}.png", records, summary)
    if not summaries:
        parser.error("No frames found in the input files")
    with (output / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    if len(all_records) > 1:
        plot_comparison(output / "comparison.png", all_records)
    print(f"Saved plots and CSV files to {output}")
    print("Note: dynF and individual accepted updates are not saved in results.h5;")
    print("edge and adhesion changes compare saved frames, so transient changes are missed.")


if __name__ == "__main__":
    main()
