"""Compare reviewed movie tracks with exported simulation centroids."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_positions(rows, keys, scale):
    return [tuple(float(row[key]) * scale for key in keys) for row in rows]


def measure(cell, nucleus, minutes):
    path = sum(math.dist(a, b) for a, b in zip(cell, cell[1:]))
    displacement = tuple(b - a for a, b in zip(cell[0], cell[-1]))
    net = math.hypot(*displacement)
    offset_start = tuple(n - c for n, c in zip(nucleus[0], cell[0]))
    offset_end = tuple(n - c for n, c in zip(nucleus[-1], cell[-1]))
    relative = None if not net else sum(
        (b - a) * d / net for a, b, d in zip(offset_start, offset_end, displacement)
    )
    return dict(cell_path_speed_um_min=path / minutes,
                cell_net_displacement_um=net,
                cell_net_to_path=net / path if path else None,
                nucleus_cell_distance_um=median(math.dist(c, n) for c, n in zip(cell, nucleus)),
                nucleus_relative_advance_um=relative)


def windows(dataset, name, segment, samples, cadence, minutes, intervals):
    samples.sort()
    if any(not math.isclose(b[0] - a[0], cadence) for a, b in zip(samples, samples[1:])):
        raise ValueError(f"{name}, segment {segment}: missing or irregular sample times")
    rows = []
    for start in range(0, len(samples) - intervals, intervals):
        block = samples[start:start + intervals + 1]
        _, indices, cell, nucleus = zip(*block)
        rows.append(dict(dataset=dataset, track_or_run=name, segment=segment, start=indices[0],
                         end=indices[-1], duration_min=minutes,
                         **measure(cell, nucleus, minutes)))
    return rows


def compare(args):
    scales = json.loads(args.scales.read_text())
    reference_minutes = float(scales["movie_min_per_frame"])
    reference_steps = float(scales["steps_per_movie_frame"])
    movie_scale = float(scales["movie_spatial_scale_um_per_px"])
    model_scale = float(scales["model_spatial_scale_um_per_px"])
    minutes_per_frame = reference_minutes
    if args.movie_settings:
        movie_settings = json.loads(args.movie_settings.read_text())
        minutes_per_frame = float(movie_settings["minutes_per_frame"])
        movie_scale = float(movie_settings["spatial_scale_um_per_pixel"])
    if any(not math.isfinite(x) or x <= 0 for x in
           (reference_minutes, reference_steps, minutes_per_frame, movie_scale, model_scale)):
        raise ValueError("Time and distance scales must be finite and positive")
    steps_per_frame = minutes_per_frame * reference_steps / reference_minutes
    movie_stride = round(steps_per_frame)
    if movie_stride < 1 or not math.isclose(steps_per_frame, movie_stride, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Movie cadence must map to an integer number of model steps")
    minutes = 4 * minutes_per_frame if args.window_minutes is None else args.window_minutes
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Window length must be finite and positive")
    intervals = round(minutes / minutes_per_frame)
    if intervals < 1 or not math.isclose(minutes, intervals * minutes_per_frame):
        raise ValueError("Window length must be a whole number of movie frame intervals")
    movie = read_rows(args.movie)
    available = {row["track_id"] for row in movie}
    cells = set(args.cells) if args.cells else available
    if cells - available:
        raise ValueError(f"Unknown movie tracks: {sorted(cells - available)}")
    cell_xy = read_positions(movie, ("cell_x_px", "cell_y_px"), movie_scale)
    nuc_xy = read_positions(movie, ("nuc_x_px", "nuc_y_px"), movie_scale)
    groups = defaultdict(list)
    for row, cell, nuc in zip(movie, cell_xy, nuc_xy):
        if row["track_id"] in cells:
            groups[row["track_id"], int(row["segment"])].append(
                (float(row["time_min"]), int(row["frame"]), cell, nuc)
            )
    paired = [
        row for (name, segment), samples in sorted(groups.items())
        for row in windows("movie", name, segment, samples, minutes_per_frame, minutes, intervals)
    ]
    if not paired:
        raise ValueError("No complete movie windows for the selected cells")

    names = set()
    for name, csv_path in args.simulation:
        if name in names:
            raise ValueError(f"Repeated simulation label: {name}")
        names.add(name)
        rows = read_rows(Path(csv_path))
        by_step = {int(row["step"]): row for row in rows}
        if len(by_step) != len(rows) or args.start_step not in by_step:
            raise ValueError(f"{name}: duplicate steps or requested start step absent")
        steps = range(args.start_step, max(by_step) + 1, movie_stride)
        missing = next((step for step in steps if step not in by_step), None)
        if missing is not None:
            raise ValueError(f"{name}: missing step {missing} at the requested movie cadence")
        sampled = [by_step[step] for step in steps]
        if any(int(row["touches_border"]) for row in sampled):
            raise ValueError(f"{name}: sampled cell touches the simulation border")
        cell_xy = read_positions(sampled, ("cell_col", "cell_row"), model_scale)
        nuc_xy = read_positions(sampled, ("nuc_col", "nuc_row"), model_scale)
        samples = [(step, step, cell, nuc) for step, cell, nuc in zip(steps, cell_xy, nuc_xy)]
        measured = windows("simulation", name, 0, samples, movie_stride, minutes, intervals)
        if not measured:
            raise ValueError(f"{name}: no complete post-start comparison window")
        paired.extend(measured)

    groups = defaultdict(list)
    for row in paired:
        groups[row["dataset"], row["track_or_run"]].append(row)
    metrics = ("cell_path_speed_um_min", "cell_net_displacement_um", "cell_net_to_path", "nucleus_cell_distance_um",
               "nucleus_relative_advance_um")
    summary = []
    for (dataset, name), rows in groups.items():
        values = {metric: [r[metric] for r in rows if r[metric] is not None] for metric in metrics}
        summary.append(dict(dataset=dataset, track_or_run=name, windows=len(rows),
                            **{f"median_{k}": median(v) if v else None for k, v in values.items()}))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("matched_windows.csv", paired), ("summary.csv", summary)):
        with (args.output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "settings.json").write_text(json.dumps(dict(
        movie=str(args.movie), scales=str(args.scales), movie_cells=sorted(cells),
        movie_settings=str(args.movie_settings) if args.movie_settings else None,
        movie_spatial_scale_um_per_px=movie_scale, model_spatial_scale_um_per_px=model_scale,
        simulations=args.simulation, start_step=args.start_step, minutes_per_frame=minutes_per_frame,
        steps_per_movie_frame=movie_stride, window_min=minutes,
        experimental_treatment="Use the source tracking manifest to verify matching conditions.",
        relative_advance="Projected along the cell's displacement in each window.",
    ), indent=2) + "\n")
    for row in summary:
        print(f"{row['dataset']} {row['track_or_run']}: {row['windows']} windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie", type=Path, required=True)
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--movie-settings", type=Path, help="Distance and cadence metadata from a new clip's pair command")
    parser.add_argument("--simulation", nargs=2, metavar=("NAME", "FRAMES_CSV"), action="append", required=True)
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--window-minutes", type=float, help="Complete window duration (default: four movie frame intervals)")
    parser.add_argument("--cells", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        compare(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
