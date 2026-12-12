"""Stream saved cell/nucleus masks into windowed migration scores (no simulation)."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import binary_erosion


DEFAULTS = dict(window_steps=10000, burn_in=0, axis_degrees=11.0,
                edge_quantile=0.02, min_speed=0.1, target_speed=1.0,
                min_windows=2)


def validate(options):
    if set(options) != set(DEFAULTS):
        raise ValueError(f"Scoring options must be {sorted(DEFAULTS)}")
    if not all(np.isfinite(v) for v in options.values()):
        raise ValueError("Scoring options must be finite")
    for key in ("window_steps", "burn_in", "min_windows"):
        if int(options[key]) != options[key]:
            raise ValueError(f"{key} must be an integer")
    if (options["window_steps"] <= 0 or options["burn_in"] < 0
            or options["min_windows"] < 1
            or not 0 <= options["edge_quantile"] < 0.5
            or not 0 < options["min_speed"] <= options["target_speed"]):
        raise ValueError("Invalid scoring options")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(path, *, horizon=None, **overrides):
    """Use full, nonoverlapping windows; require exact saved window endpoints.

    Axis is fixed in the laboratory frame, measured from +row toward +column.
    Each window chooses its forward sign from cell displacement, never signal
    polarity. Global directionality separately penalizes back-and-forth motion.
    Memory use is one pair of masks plus small per-frame feature records.
    """
    options = {**DEFAULTS, **overrides}
    validate(options)
    path = Path(path)
    if path.is_dir():
        path = path / "results.h5"
    angle = np.deg2rad(options["axis_degrees"])
    axis = np.array([np.cos(angle), np.sin(angle)])
    frames = []
    with h5py.File(path, "r") as f:
        if any(k not in f for k in ("t", "cell", "nuc")):
            raise ValueError("Missing t, cell or nuc dataset")
        steps = np.asarray(f["t"][:])
        if (steps.ndim != 1 or len(steps) < 2 or not np.isfinite(steps).all()
                or np.any(steps != np.floor(steps)) or np.any(np.diff(steps) <= 0)):
            raise ValueError("t must contain at least two increasing integer steps")
        for k in ("cell", "nuc"):
            if f[k].ndim != 3 or len(f[k]) < len(steps) or f[k].shape[1:] != f["cell"].shape[1:]:
                raise ValueError(f"Invalid mask dimensions: {k}")
        end = int(steps[-1]) if horizon is None else horizon
        start = options["burn_in"]
        if start not in steps or end not in steps or end <= start:
            raise ValueError("Burn-in and horizon must be saved steps with horizon > burn-in")
        endpoints = np.arange(start, end + 1, options["window_steps"])
        if not np.isin(endpoints, steps).all():
            raise ValueError("Every full window endpoint must be a saved step")
        metadata = {}
        for k, v in f.attrs.items():
            v = v.item() if isinstance(v, np.generic) else v
            if isinstance(v, bytes):
                v = v.decode()
            if isinstance(v, (str, int, float, bool)):
                metadata[k] = v
        for index in np.flatnonzero((steps >= start) & (steps <= end)):
            cell, nuc = np.asarray(f["cell"][index]), np.asarray(f["nuc"][index])
            if not np.isfinite(cell).all() or not np.isfinite(nuc).all():
                raise ValueError(f"Nonfinite mask at step {steps[index]}")
            cell, nuc = cell != 0, nuc != 0
            if not cell.any() or not nuc.any() or np.any(nuc & ~cell):
                raise ValueError(f"Empty mask or nucleus outside cell at step {steps[index]}")
            cp = np.column_stack(np.nonzero(cell)).astype(float)
            nc = np.column_stack(np.nonzero(nuc)).mean(axis=0)
            center = cp.mean(axis=0)
            # Same 8-neighbor boundary and True out-of-grid padding as the
            # model and analyze_ac_boundary, without importing plotting tools.
            boundary = cell & ~binary_erosion(cell, structure=np.ones((3, 3)), border_value=1)
            edge = np.column_stack(np.nonzero(boundary))
            lo, hi = np.quantile(edge @ axis, [options["edge_quantile"], 1 - options["edge_quantile"]])
            spread = np.linalg.eigvalsh((cp - center).T @ (cp - center) / len(cp))
            frames.append(dict(step=int(steps[index]), cell_row=float(center[0]),
                               cell_col=float(center[1]), nuc_row=float(nc[0]), nuc_col=float(nc[1]),
                               low_edge_px=float(lo), high_edge_px=float(hi),
                               area_px=int(cell.sum()), length_px=float(hi - lo),
                               elongation=float(np.sqrt(spread[-1] / max(spread[0], 1e-12))),
                               nuc_offset_px=float(np.linalg.norm(nc - center)),
                               touches_border=int(cell[0].any() or cell[-1].any() or cell[:, 0].any() or cell[:, -1].any())))
    by_step = {r["step"]: i for i, r in enumerate(frames)}
    windows = []
    signs = []
    longest = consecutive = 0
    for a, b in zip(endpoints[:-1], endpoints[1:]):
        segment = frames[by_step[a]:by_step[b] + 1]
        old, new = segment[0], segment[-1]
        rate = 1000 / (b - a)
        displacement = np.array([new[f"cell_{k}"] - old[f"cell_{k}"] for k in ("row", "col")])
        signed_speed = float(displacement @ axis * rate)
        sign = 1 if signed_speed >= 0 else -1
        front, rear = ("high_edge_px", "low_edge_px") if sign > 0 else ("low_edge_px", "high_edge_px")
        nuc_delta = np.array([new[f"nuc_{k}"] - old[f"nuc_{k}"] for k in ("row", "col")])
        advances = dict(cell_speed=abs(signed_speed), nuc_speed=float(nuc_delta @ axis * sign * rate),
                        front_speed=(new[front] - old[front]) * sign * rate,
                        rear_speed=(new[rear] - old[rear]) * sign * rate)
        coordinated = all(v >= options["min_speed"] for v in advances.values())
        same_direction = bool(windows) and windows[-1]["direction"] == sign
        consecutive = (consecutive + 1 if same_direction else 1) if coordinated else 0
        longest = max(longest, consecutive)
        if abs(signed_speed) >= options["min_speed"]:
            signs.append(sign)  # Pauses do not hide a subsequent reversal.
        windows.append(dict(start_step=int(a), end_step=int(b), direction=sign,
                            signed_cell_speed=signed_speed, **advances, coordinated=int(coordinated)))
    # Score and aggregate statistics use the same complete-window span.
    used = frames[:by_step[int(endpoints[-1])] + 1]
    centers = np.array([[r["cell_row"], r["cell_col"]] for r in used])
    path_length = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
    net = float(np.linalg.norm(centers[-1] - centers[0]))
    directionality = min(net / path_length, 1.0) if path_length > 0 else 0.0
    fraction = float(np.mean([w["coordinated"] for w in windows])) if windows else 0.0
    progress = float(np.mean([min(w["cell_speed"] / options["target_speed"], 1) for w in windows])) if windows else 0.0
    eligible = len(windows) >= options["min_windows"] and not any(r["touches_border"] for r in used)
    summary = dict(score=100 * fraction * progress * directionality if eligible else None,
                   eligible=eligible, windows=len(windows), coordinated_fraction=fraction,
                   longest_coordinated_windows=longest, directionality=directionality,
                   progress_factor=progress, net_displacement_px=net, path_length_px=path_length,
                   reversals=sum(a != b for a, b in zip(signs[:-1], signs[1:])),
                   paused_fraction=float(np.mean([w["cell_speed"] < options["min_speed"] for w in windows])) if windows else None,
                   mean_length_px=float(np.mean([r["length_px"] for r in used])),
                   mean_area_px=float(np.mean([r["area_px"] for r in used])),
                   mean_elongation=float(np.mean([r["elongation"] for r in used])),
                   max_nuc_offset_px=float(max(r["nuc_offset_px"] for r in used)),
                   touches_border=any(r["touches_border"] for r in used),
                   requested_horizon=end, scored_through_step=int(endpoints[-1]),
                   discarded_tail_steps=int(end - endpoints[-1]))
    stat = path.stat()
    manifest = dict(source_path=str(path.resolve()), source_size_bytes=stat.st_size,
                    source_mtime_ns=stat.st_mtime_ns, saved_run_metadata=metadata,
                    scoring_version=1, options=options, horizon=end)
    return summary, windows, frames, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizon", type=int)
    for k, v in DEFAULTS.items():
        parser.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = vars(parser.parse_args())
    source, output, horizon = (args.pop(k) for k in ("input", "output", "horizon"))
    try:
        summary, windows, frames, manifest = score(source, horizon=horizon, **args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output = output or (source if source.is_dir() else source.parent) / "diagnostics" / "scoring"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", [summary])
    if windows:
        write_csv(output / "windows.csv", windows)
    write_csv(output / "frames.csv", frames)
    (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
