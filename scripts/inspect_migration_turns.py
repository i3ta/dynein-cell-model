"""Plot edge and nucleus motion along the initial direction of migration."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_paired_migration import read_rows
from score_migration import write_csv


def inspect(run, scales, start, split, end, smooth_minutes, output):
    scoring = run / "diagnostics/scoring"
    manifest = json.loads((scoring / "input_manifest.json").read_text())
    angle = math.radians(float(manifest["options"]["axis_degrees"]))
    saved = {int(row["step"]): row for row in read_rows(scoring / "frames.csv")}
    steps = np.array(sorted(step for step in saved if start <= step <= end))
    if not {start, split, end}.issubset(steps):
        raise ValueError(f"{run.name}: start, split, and end must all be saved steps")
    rows = [saved[step] for step in steps]
    if any(int(row["touches_border"]) for row in rows) or np.any(np.diff(steps) != steps[1] - steps[0]):
        raise ValueError(f"{run.name}: expected equally spaced samples away from the border")

    def column(key):
        return np.array([float(row[key]) for row in rows])

    cell = column("cell_row") * math.cos(angle) + column("cell_col") * math.sin(angle)
    nucleus = column("nuc_row") * math.cos(angle) + column("nuc_col") * math.sin(angle)
    split_index = int(np.searchsorted(steps, split))
    direction = int(np.sign(cell[split_index] - cell[0]))
    if direction == 0:
        raise ValueError(f"{run.name}: no initial net movement along the scoring axis")
    front, rear = ("high_edge_px", "low_edge_px") if direction > 0 else ("low_edge_px", "high_edge_px")
    scale = scales["model_spatial_scale_um_per_px"]
    paths = {"Cell": cell, "Nucleus": nucleus, "Initial front": column(front), "Initial rear": column(rear)}
    displacement = {name: direction * scale * (path - path[0]) for name, path in paths.items()}
    offset = direction * scale * (nucleus - cell)
    minutes_per_step = scales["movie_min_per_frame"] / scales["steps_per_movie_frame"]
    half_width = smooth_minutes / (2 * minutes_per_step)
    smooth = {name: np.array([series[np.abs(steps - step) <= half_width].mean() for step in steps])
              for name, series in displacement.items()}

    peak_index = int(np.argmax(smooth["Cell"]))
    turned = displacement["Cell"][-1] < displacement["Cell"][split_index]
    peak_step = int(steps[peak_index])

    fig, (motion, coupling) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    fig.suptitle(run.name)
    for name, values in displacement.items():
        line, = motion.plot(steps / 1000, smooth[name], label=name)
        motion.plot(steps / 1000, values, color=line.get_color(), alpha=0.22, linewidth=0.8)
    motion.set_ylabel("Forward displacement (µm)")
    motion.legend(ncols=4)
    coupling.plot(steps / 1000, offset, label="Nucleus ahead (+) or behind (−)")
    coupling.plot(steps / 1000, scale * column("nuc_offset_px"), label="Centroid separation")
    coupling.set_ylabel("Nucleus relative to cell (µm)")
    coupling.set_xlabel("Model step (thousands)")
    coupling.legend()
    for ax in (motion, coupling):
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.axvline(split / 1000, color="0.5", linestyle=":", linewidth=1)
        if turned:
            ax.axvline(peak_step / 1000, color="0.35", linestyle="--", linewidth=1)
    fig.savefig(output / f"{run.name}.png", dpi=160)
    plt.close(fig)

    write_csv(output / f"{run.name}.csv", [
        dict(step=int(step), minutes_since_start=(step - start) * minutes_per_step,
             cell_advance_um=displacement["Cell"][i], front_advance_um=displacement["Initial front"][i],
             rear_advance_um=displacement["Initial rear"][i], nucleus_advance_um=displacement["Nucleus"][i],
             nucleus_ahead_um=offset[i], nucleus_cell_distance_um=float(rows[i]["nuc_offset_px"]) * scale)
        for i, step in enumerate(steps)
    ])
    peak = f"smoothed cell maximum at {peak_step:,}" if turned else "cell continued forward in second half"
    print(f"{run.name}: {peak}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--scales", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-step", type=int, default=100000)
    parser.add_argument("--split-step", type=int, default=420000)
    parser.add_argument("--end-step", type=int, default=740000)
    parser.add_argument("--smooth-minutes", type=float, default=8, help="Width of the centered plot average")
    args = parser.parse_args()
    if not args.start_step < args.split_step < args.end_step or not math.isfinite(args.smooth_minutes) or args.smooth_minutes < 0:
        parser.error("Expected start < split < end and a finite nonnegative smoothing width")
    try:
        scales = json.loads(args.scales.read_text())
        args.output.mkdir(parents=True, exist_ok=True)
        for run in args.runs:
            inspect(run, scales, args.start_step, args.split_step, args.end_step, args.smooth_minutes, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
