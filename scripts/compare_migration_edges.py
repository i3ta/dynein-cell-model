"""Compare reviewed movie body edges with saved simulation body edges."""

import argparse
import csv
import json
import math
from pathlib import Path

from compare_paired_migration import read_rows


def window(dataset, name, indices, positions, scale, cadence, threshold):
    # Each position is (centroid, low edge, high edge) along the lane axis.
    center, low, high = zip(*positions)
    travel = center[-1] - center[0]
    direction = 1 if travel > 0 else -1 if travel < 0 else 0
    front, rear = (high, low) if direction > 0 else (low, high)
    deltas = [
        tuple(direction * scale * (track[i + 1] - track[i]) for track in (center, front, rear))
        for i in range(len(indices) - 1)
    ]
    cell, leading, trailing = map(sum, zip(*deltas))
    return dict(dataset=dataset, run=name, start=indices[0], end=indices[-1],
                duration_min=cadence * len(deltas), cell_advance_um=cell, front_advance_um=leading,
                rear_advance_um=trailing, both_ends_advance=int(leading > threshold and trailing > threshold),
                cell_and_both_ends_advance=int(min(cell, leading, trailing) > threshold),
                both_ends_forward_intervals=sum(min(f, r) > threshold for _, f, r in deltas),
                intervals=len(deltas))


def compare(args):
    scales = json.loads(args.scales.read_text())
    cadence = float(scales["movie_min_per_frame"])
    model_stride = int(scales["steps_per_movie_frame"])
    movie_scale = float(scales["movie_spatial_scale_um_per_px"])
    model_scale = float(scales["model_spatial_scale_um_per_px"])
    if any(not math.isfinite(x) or x <= 0 for x in (cadence, model_stride, movie_scale, model_scale)):
        raise ValueError("Time and distance scales must be finite and positive")
    if not math.isfinite(args.min_advance_um) or args.min_advance_um < 0:
        raise ValueError("Minimum advance must be finite and nonnegative")
    movie = {(r["cell"], int(r["frame"])): r for r in read_rows(args.movie_edges)}
    results = []
    intervals = None
    for name, first, last in args.clip:
        frames = range(int(first), int(last) + 1)
        if len(frames) < 2 or (intervals is not None and len(frames) - 1 != intervals):
            raise ValueError("Use movie clips of the same duration with at least two frames")
        intervals = len(frames) - 1
        positions = [tuple(float(movie[name, i][key]) for key in ("cell_y", "low_edge_y", "high_edge_y"))
                     for i in frames]
        results.append(window("S3", name, frames, positions, movie_scale, cadence, args.min_advance_um))

    for entry in read_rows(args.runs):
        score = Path(entry["source"]) / "diagnostics/scoring"
        manifest = json.loads((score / "input_manifest.json").read_text())
        options = manifest["options"]
        if not math.isclose(float(options["edge_quantile"]), 0.02):
            raise ValueError(f"{entry['run']}: expected 2nd and 98th percentile edges")
        angle = math.radians(float(options["axis_degrees"]))
        frames = {int(r["step"]): r for r in read_rows(score / "frames.csv")}
        steps = list(range(args.start_step, max(frames) + 1, model_stride))
        if any(step not in frames for step in steps):
            raise ValueError(f"{entry['run']}: missing a saved frame at the requested cadence")
        for i in range(0, len(steps) - intervals, intervals):
            indices = steps[i:i + intervals + 1]
            sampled = [frames[step] for step in indices]
            if any(int(r["touches_border"]) for r in sampled):
                continue
            positions = [
                (float(r["cell_row"]) * math.cos(angle) + float(r["cell_col"]) * math.sin(angle),
                 float(r["low_edge_px"]), float(r["high_edge_px"]))
                for r in sampled
            ]
            results.append(window("simulation", entry["run"], indices, positions, model_scale, cadence,
                                  args.min_advance_um))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "edge_windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.output / "settings.json").write_text(json.dumps(dict(
        movie_edges=str(args.movie_edges), clips=args.clip, movie_axis="image rows",
        simulation_runs=str(args.runs), simulation_axis="as recorded in each scoring manifest",
        model_start_step=args.start_step, scales=str(args.scales), min_advance_um=args.min_advance_um,
        direction="Window cell-centroid displacement projected on each dataset's lane axis.",
    ), indent=2) + "\n")
    print(f"Wrote {len(results)} windows to {args.output / 'edge_windows.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-edges", type=Path, required=True)
    parser.add_argument("--clip", nargs=3, metavar=("CELL", "FIRST_FRAME", "LAST_FRAME"),
                        action="append", required=True)
    parser.add_argument("--runs", type=Path, required=True, help="Parameter and seed table with source directories")
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--start-step", type=int, default=100000)
    parser.add_argument("--min-advance-um", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        compare(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
