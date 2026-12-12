"""Track cell edges, nucleus motion, and adhesion changes relative to A and AC.

Usage: python scripts/analyze_polarity_edges.py RUN_DIR_OR_RESULTS_H5
Reads saved frames only; never launches or modifies a simulation.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_ac_boundary import inner_boundary


def coords(mask):
    return np.column_stack(np.nonzero(mask)).astype(float)


def polarity(signal, domain, threshold, min_strength):
    """Signal centroid minus domain centroid; uniform fields have zero polarity.

    Normalize offset by domain RMS radius. AC weights are excess above the
    model's source cutoff; A weights are its positive concentrations.
    """
    points = coords(domain)
    if not len(points):
        return np.full(2, np.nan), np.nan
    center = points.mean(axis=0)
    weights = np.maximum(signal[domain].astype(float) - threshold, 0)
    total = weights.sum()
    if total <= 0:
        return np.full(2, np.nan), 0.0
    offset = np.sum((points - center) * weights[:, None], axis=0) / total
    norm = np.linalg.norm(offset)
    radius = np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1)))
    strength = norm / radius if radius > 0 else 0.0
    axis = offset / norm if norm > 1e-12 and strength >= min_strength else np.full(2, np.nan)
    return axis, float(strength)


def extents(points, origin, axis, quantile):
    return np.quantile((points - origin) @ axis, [quantile, 1 - quantile])


def frame(f, index, threshold, min_strength):
    cell, nuc, adh = (f[k][index] != 0 for k in ("cell", "nuc", "adh"))
    cp, np_ = coords(cell), coords(nuc)
    if not len(cp) or not len(np_) or np.any(nuc & ~cell):
        raise ValueError(f"Frame {index}: empty mask or nucleus outside cell")
    signals = {k: f[k][index] for k in ("A", "AC")}
    if any(not np.isfinite(s[cell]).all() for s in signals.values()):
        raise ValueError(f"Frame {index}: nonfinite signal")
    axes, strengths = {}, {}
    for key in signals:
        axes[key], strengths[key] = polarity(
            signals[key], cell if key == "A" else cell & ~nuc,
            0 if key == "A" else threshold, min_strength,
        )
    return dict(cell=cell, nuc=nuc, adh=adh, cp=cp, np=np_,
                center=cp.mean(axis=0), nucleus=np_.mean(axis=0),
                edge=coords(inner_boundary(cell)), axes=axes, strengths=strengths)


def interval(previous, current, axis, quantile, delta_steps):
    """Freeze both the projection axis and origin at the previous frame.

    Positive rear-edge advance means the trailing edge moves forward.
    Loss counts compare occupied sites at endpoints, not individual events.
    """
    origin = previous["center"]
    old_rear, old_front = extents(previous["edge"], origin, axis, quantile)
    new_rear, new_front = extents(current["edge"], origin, axis, quantile)
    rate = 1000 / delta_steps
    result = {
        "front_advance_px_per_1000_steps": (new_front - old_front) * rate,
        "rear_advance_px_per_1000_steps": (new_rear - old_rear) * rate,
        "cell_advance_px_per_1000_steps": np.dot(current["center"] - origin, axis) * rate,
        "nuc_advance_px_per_1000_steps": np.dot(current["nucleus"] - previous["nucleus"], axis) * rate,
    }
    rr, cc = np.ogrid[:previous["cell"].shape[0], :previous["cell"].shape[1]]
    projection = (rr - origin[0]) * axis[0] + (cc - origin[1]) * axis[1]
    masks = {"front": projection >= 0, "rear": projection < 0}
    gained = current["cell"] & ~previous["cell"]
    lost = previous["cell"] & ~current["cell"]
    lost_adh = previous["adh"] & ~current["adh"]
    for side, mask in masks.items():
        occupied = np.count_nonzero(previous["adh"] & mask)
        disappeared = np.count_nonzero(lost_adh & mask)
        result[f"{side}_gained_pixels"] = int(np.count_nonzero(gained & mask))
        result[f"{side}_lost_pixels"] = int(np.count_nonzero(lost & mask))
        result[f"{side}_adh_sites_start"] = int(occupied)
        result[f"{side}_adh_sites_lost"] = int(disappeared)
        result[f"{side}_adh_lost_fraction"] = disappeared / occupied if occupied else np.nan
    return result


INTERVAL_KEYS = (
    "front_advance_px_per_1000_steps", "rear_advance_px_per_1000_steps",
    "cell_advance_px_per_1000_steps", "nuc_advance_px_per_1000_steps",
) + tuple(f"{side}_{suffix}" for side in ("front", "rear") for suffix in (
    "gained_pixels", "lost_pixels", "adh_sites_start", "adh_sites_lost", "adh_lost_fraction"))


def analyze(path, threshold=0.1, min_strength=0.05, quantile=0.02):
    records, previous = [], None
    with h5py.File(path, "r") as f:
        for key in ("t", "cell", "nuc", "adh", "A", "AC"):
            if key not in f:
                raise ValueError(f"Missing dataset {key}")
        steps = np.asarray(f["t"][:], dtype=float)
        if steps.ndim != 1 or not len(steps) or not np.isfinite(steps).all() or np.any(np.diff(steps) <= 0):
            raise ValueError("t must be a nonempty, increasing vector of finite steps")
        shape = f["cell"].shape
        for key in ("cell", "nuc", "adh", "A", "AC"):
            ds = f[key]
            if ds.ndim != 3 or ds.shape[0] < len(steps) or ds.shape[1:] != shape[1:]:
                raise ValueError(f"Invalid or inconsistent grid/frame dimensions for {key}")
        metadata = {}
        for key, value in f.attrs.items():
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, bytes):
                value = value.decode()
            if isinstance(value, (str, float, int, bool)):
                metadata[key] = value
        for i, step in enumerate(steps):
            current = frame(f, i, threshold, min_strength)
            if not len(current["edge"]):
                raise ValueError(f"Frame {i}: no cell boundary")
            row = {"step": step}
            for key in ("A", "AC"):
                axis = current["axes"][key]
                valid = np.isfinite(axis).all()
                row.update({f"{key}_strength": current["strengths"][key],
                            f"{key}_axis_row": axis[0], f"{key}_axis_col": axis[1],
                            f"{key}_valid": int(valid)})
                rear, front = extents(current["edge"], current["center"], axis, quantile) if valid else (np.nan, np.nan)
                row[f"{key}_rear_position_px"] = rear
                row[f"{key}_front_position_px"] = front
                row[f"{key}_nuc_offset_px"] = np.dot(current["nucleus"] - current["center"], axis)
                row[f"{key}_turn_deg"] = np.nan
                values = dict.fromkeys(INTERVAL_KEYS, np.nan)
                if previous is not None and np.isfinite(previous["axes"][key]).all():
                    # Even if the current direction is weak, the interval's
                    # start direction still defines a meaningful projection.
                    old_axis = previous["axes"][key]
                    values = interval(previous, current, old_axis, quantile, step - steps[i - 1])
                    if valid:
                        row[f"{key}_turn_deg"] = np.degrees(np.arccos(np.clip(np.dot(old_axis, axis), -1, 1)))
                row.update({f"{key}_{k}": v for k, v in values.items()})
            row["A_AC_alignment_cosine"] = np.dot(current["axes"]["A"], current["axes"]["AC"])
            records.append(row)
            previous = current
            if (i + 1) % 50 == 0 or i + 1 == len(steps):
                print(f"  {i + 1}/{len(steps)} frames", flush=True)
    return records, metadata


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smooth(values, window, break_before=None):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    breaks = np.zeros(len(values), dtype=bool) if break_before is None else break_before
    result = np.full_like(values, np.nan)
    start = 0
    while start < len(values):
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < len(values) and valid[end] and not breaks[end]:
            end += 1
        # Never smooth across a weak-direction gap or a direction flip.
        kernel = np.ones(min(window, end - start))
        total = np.convolve(values[start:end], kernel, mode="same")
        count = np.convolve(np.ones(end - start), kernel, mode="same")
        result[start:end] = total / count
        start = end
    return result


def plot(output, records, name, min_strength, window):
    t = np.array([r["step"] for r in records])
    get = lambda key: np.array([r[key] for r in records], dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    for key in ("A", "AC"):
        axes[0].plot(t, get(f"{key}_strength"), label=key)
    axes[0].axhline(min_strength, color="0.4", ls="--", label="Direction validity cutoff")
    axes[0].set_ylabel("Normalized polarity strength")
    axes[0].legend()
    axes[1].plot(t, get("A_AC_alignment_cosine"))
    axes[1].axhline(0, color="0.7")
    axes[1].set(ylabel="A / AC direction cosine", ylim=(-1.05, 1.05), xlabel="Simulation step")
    fig.suptitle(f"{name}: +1 aligned, -1 opposite; gaps indicate weak polarity")
    fig.savefig(output / "polarity.png", dpi=160)
    plt.close(fig)
    for key in ("A", "AC"):
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
        breaks = get(f"{key}_turn_deg") > 90
        # A turn at frame i changes the START axis of interval i+1.
        interval_breaks = np.r_[False, breaks[:-1]]
        for suffix, label in (("front_position_px", "Leading cell edge"), ("rear_position_px", "Trailing cell edge"), ("nuc_offset_px", "Nucleus center")):
            values = get(f"{key}_{suffix}")
            values[breaks] = np.nan
            axes[0].plot(t, values, label=label)
        axes[0].set(ylabel="Position relative to cell center (px)", title="Current-axis geometry; jumps after flips are omitted")
        axes[0].legend(fontsize=8)
        for suffix, label in (("front", "Leading edge"), ("rear", "Trailing edge"), ("cell", "Cell center"), ("nuc", "Nucleus")):
            axes[1].plot(t, smooth(get(f"{key}_{suffix}_advance_px_per_1000_steps"), window, interval_breaks), label=label)
        axes[1].axhline(0, color="0.7")
        axes[1].set(ylabel="Advance (px / 1,000 steps)", title="Actual motion projected onto interval START polarity; positive is forward")
        axes[1].legend(fontsize=8)
        for side in ("front", "rear"):
            net = get(f"{key}_{side}_gained_pixels") - get(f"{key}_{side}_lost_pixels")
            axes[2].plot(t, smooth(net, window, interval_breaks), label=side)
            axes[3].plot(t, 100 * smooth(get(f"{key}_{side}_adh_lost_fraction"), window, interval_breaks), label=side)
        axes[2].axhline(0, color="0.7")
        axes[2].set(ylabel="Net cell pixels gained", title="Endpoint mask changes: gains minus losses")
        axes[3].set(ylabel="Adhesion sites absent at interval end (%)", xlabel="Simulation step", ylim=(-2, 102))
        for ax in axes[2:]:
            ax.legend(fontsize=8)
        fig.suptitle(f"{name}: {key} polarity; interval traces use a {window}-frame moving mean")
        fig.savefig(output / f"edges_{key}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--ac-threshold", type=float, default=0.1)
    parser.add_argument("--min-strength", type=float, default=0.05, help="Analysis-only offset/RMS-radius cutoff for a reliable direction")
    parser.add_argument("--edge-quantile", type=float, default=0.02, help="Use 2nd/98th percentile projections by default")
    parser.add_argument("--window", type=int, default=5, help="Plot smoothing in saved frames; CSV is unsmoothed")
    args = parser.parse_args()
    if not np.isfinite(args.ac_threshold) or not 0 < args.min_strength < 1 or not 0 <= args.edge_quantile < 0.5 or args.window < 1:
        parser.error("Invalid analysis threshold, strength, edge quantile, or smoothing window")
    path = args.input / "results.h5" if args.input.is_dir() else args.input
    output = args.output or path.parent / "diagnostics" / "polarity"
    name = args.name or path.parent.name
    try:
        records, metadata = analyze(path, args.ac_threshold, args.min_strength, args.edge_quantile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timeseries.csv", records)
    summary = {"experiment": name, "frames": len(records), "last_step": records[-1]["step"]}
    for key in ("A", "AC"):
        valid = np.array([r[f"{key}_valid"] for r in records], dtype=bool)
        summary[f"{key}_valid_direction_fraction"] = float(valid.mean())
        summary[f"{key}_sampled_turns_over_90_deg"] = sum(r[f"{key}_turn_deg"] > 90 for r in records)
    cosine = np.array([r["A_AC_alignment_cosine"] for r in records])
    valid = np.isfinite(cosine)
    summary["both_directions_valid_frames"] = int(valid.sum())
    summary["opposite_directions_fraction_when_both_valid"] = float(np.mean(cosine[valid] < 0)) if valid.any() else np.nan
    write_csv(output / "summary.csv", [summary])
    stat = path.stat()
    (output / "input_manifest.json").write_text(json.dumps({
        "source_path": str(path.resolve()), "source_size_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns, "saved_run_metadata": metadata,
        "ac_threshold": args.ac_threshold, "min_strength": args.min_strength,
        "edge_quantile": args.edge_quantile, "plot_window": args.window,
        "interpretation": "Directions are signal-centroid offsets relative to each signal domain. Interval motion and site changes use the previous frame axis and origin. Site loss is not a count of all detachment events; no forces or adhesion identities are reconstructed.",
    }, indent=2) + "\n")
    plot(output, records, name, args.min_strength, min(args.window, len(records)))
    print(f"Saved polarity/edge plots and CSVs to {output}")
    print("Weak directions are omitted. Changing polarity is not counted as edge translation.")


if __name__ == "__main__":
    main()
