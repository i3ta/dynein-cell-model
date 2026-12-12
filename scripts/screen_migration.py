"""Prepare staged Cross22 searches and rank completed stages; never launch runs."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.stats import qmc
import yaml

from score_migration import DEFAULTS, score, validate, write_csv


def merge(left, right):
    result = copy.deepcopy(left)
    for k, v in right.items():
        result[k] = merge(result[k], v) if isinstance(v, dict) and isinstance(result.get(k), dict) else copy.deepcopy(v)
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit_stage(campaign, folder, index, names):
    config = copy.deepcopy(campaign["workflow"])
    horizon = campaign["stages"][index]["steps"]
    config["output_root"] = str((folder / f"stage_{index:02d}" / "runs").resolve())
    config["screening_runs"] = names
    config["scoring"] = campaign["scoring"]
    # Keep original comparison definitions valid; screening targets only names
    # in screening_runs, never the inherited full experiments or figures.
    config["runs"].update({name: {**campaign["candidates"][name], "num_iters": horizon}
                          for name in names})
    destination = folder / f"stage_{index:02d}.yaml"
    if destination.exists():
        raise ValueError(f"Refusing to replace {destination}")
    destination.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Prepared {len(names)} runs at {horizon} steps: {destination}")
    print(f"uv run snakemake --cores 4 screening --resources simulations=1 --configfile {destination}")


def initialize(spec_path, folder):
    spec = yaml.safe_load(spec_path.read_text())
    if folder.exists():
        raise ValueError("Campaign output directory already exists; choose a new directory")
    count = spec["samples"]
    if not isinstance(count, int) or count < 1:
        raise ValueError("samples must be a positive integer")
    stages = spec["stages"]
    scoring = {**DEFAULTS, **spec.get("scoring", {})}
    validate(scoring)
    workflow = yaml.safe_load(Path("experiments/cross22.yaml").read_text())
    for source in spec.get("workflow_configs", []):
        workflow = merge(workflow, yaml.safe_load(Path(source).read_text()))
    if workflow.get("existing_results"):
        raise ValueError("Screening requires simulation mode, not existing_results")
    # Freeze complete starting configuration into each candidate.
    base_path = Path(workflow["base_run"]) / "config.yaml"
    base = merge(yaml.safe_load(base_path.read_text()), workflow.get("defaults", {}))
    base.update(spec.get("fixed", {}))
    if not isinstance(base["save_t"], int) or base["save_t"] <= 0:
        raise ValueError("save_t must be a positive integer")
    space = spec["parameters"]
    if not space or any(k not in base or k in {"seed", "num_iters", "save_t"} for k in space):
        raise ValueError("Search existing model parameters only; set seed/save_t in fixed")
    if set(space) & set(spec.get("fixed", {})):
        raise ValueError("A parameter cannot be both fixed and searched")
    for stage in stages:
        if (not isinstance(stage["steps"], int) or stage["steps"] <= scoring["burn_in"]
                or stage["steps"] % base["save_t"]
                or scoring["burn_in"] % base["save_t"]
                or scoring["window_steps"] % base["save_t"]
                or (stage["steps"] - scoring["burn_in"]) // scoring["window_steps"] < scoring["min_windows"]):
            raise ValueError("Stage horizons must support scoring windows and divide by save_t")
    if not stages or any(a["steps"] >= b["steps"] for a, b in zip(stages[:-1], stages[1:])):
        raise ValueError("Stages must have strictly increasing horizons")
    remaining = count
    for stage in stages[1:]:
        keep, explore = stage["top"], stage.get("explore", 0)
        if (not isinstance(keep, int) or not isinstance(explore, int)
                or keep < 1 or explore < 0 or keep + explore > remaining):
            raise ValueError("Promotion quotas must be positive and fit the preceding stage")
        remaining = keep + explore
    samples = qmc.LatinHypercube(d=len(space), seed=spec.get("design_seed", 0)).random(count)
    candidates = {}
    for i, sample in enumerate(samples):
        candidate = copy.deepcopy(base)
        for (key, bounds), value in zip(space.items(), sample):
            if "choices" in bounds:
                choices = bounds["choices"]
                if not choices or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in choices):
                    raise ValueError(f"Invalid choices for {key}")
                candidate[key] = choices[min(int(value * len(choices)), len(choices) - 1)]
            else:
                low, high = bounds["min"], bounds["max"]
                if not np.isfinite([low, high]).all() or low >= high or (bounds.get("log", False) and low <= 0):
                    raise ValueError(f"Invalid bounds for {key}")
                candidate[key] = float(np.exp(np.log(low) + value * np.log(high / low)) if bounds.get("log", False) else low + value * (high - low))
                if isinstance(base[key], int):
                    raise ValueError(f"Use choices for integer parameter {key}")
        candidates[f"screen_{i:03d}"] = candidate
    reference = {**base, **spec.get("reference", {})}
    candidates["screen_reference"] = reference
    for candidate in candidates.values():
        if candidate["save_t"] != base["save_t"]:
            raise ValueError("All candidates must use the same save_t")
    sources = [base_path, *(Path(workflow["base_run"]) / name for name in ("cell.png", "A.png", "AC.png", "I.png", "IC.png")),
               Path("examples/run_model.cpp"), Path("scripts/run_cross22_simulation.py"),
               Path("scripts/create_cross22_experiments.py"), Path("scripts/score_migration.py"),
               Path("scripts/screen_migration.py"),
               *sorted(Path("src/dynein_cell_model").rglob("*.cpp")),
               *sorted(Path("src/dynein_cell_model").rglob("*.h"))]
    campaign = dict(version=1, specification=spec, stages=stages, scoring=scoring,
                    workflow=workflow, candidates=candidates,
                    input_hashes={str(p.resolve()): digest(p) for p in sources})
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(json.dumps(campaign, indent=2, allow_nan=False) + "\n")
    emit_stage(campaign, folder, 0, list(candidates))


def advance(folder, index):
    campaign = json.loads((folder / "campaign.json").read_text())
    if not 0 <= index < len(campaign["stages"]):
        raise ValueError("Stage index out of range")
    config_path = folder / f"stage_{index:02d}.yaml"
    config = yaml.safe_load(config_path.read_text())
    names = config["screening_runs"]
    horizon = campaign["stages"][index]["steps"]
    for path, expected in campaign["input_hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"Starting input changed since campaign creation: {path}")
    rows, manifests = [], {}
    for name in names:
        if not re.fullmatch(r"screen_(?:\d{3,}|reference)", name) or name not in campaign["candidates"]:
            raise ValueError(f"Invalid candidate {name}")
        run_dir = Path(config["output_root"]) / name
        expected = {**campaign["candidates"][name], "num_iters": horizon}
        actual = yaml.safe_load((run_dir / "config.yaml").read_text())
        if actual != expected or config["runs"][name] != expected:
            raise ValueError(f"Configuration mismatch: {name}")
        with h5py.File(run_dir / "results.h5", "r") as f:
            attributes = dict(initial_seed=expected["seed"], configured_num_iters=horizon,
                              initial_save_t=expected["save_t"], initial_s2=expected["s2"],
                              initial_s2_c=expected["s2_c"],
                              initial_diffusion_backend=expected.get("diffusion_backend", "eigen"))
            for key, value in attributes.items():
                saved = f.attrs.get(key)
                if isinstance(saved, bytes):
                    saved = saved.decode()
                if saved != value:
                    raise ValueError(f"Saved metadata mismatch: {name}: {key}")
            if not np.array_equal(f["t"][:], np.arange(0, horizon + 1, expected["save_t"])):
                raise ValueError(f"Incomplete or inconsistent saved times: {name}")
        summary, windows, frames, manifest = score(run_dir, horizon=horizon, **campaign["scoring"])
        output = run_dir / "diagnostics" / "scoring"
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "summary.csv", [summary])
        write_csv(output / "windows.csv", windows)
        write_csv(output / "frames.csv", frames)
        (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        rows.append(dict(candidate=name, **summary))
        manifests[name] = manifest
    rows.sort(key=lambda r: (not r["eligible"], -(r["score"] or 0), r["candidate"]))
    write_csv(folder / f"stage_{index:02d}_ranking.csv", rows)
    selected = ["screen_reference"]
    reasons = {"screen_reference": "reference"}
    if index + 1 < len(campaign["stages"]):
        quota = campaign["stages"][index + 1]
        eligible = [r["candidate"] for r in rows if r["eligible"] and r["candidate"] != "screen_reference"]
        if len(eligible) < quota["top"] + quota.get("explore", 0):
            raise ValueError("Too few eligible candidates for promotion; inspect ranking and create a revised campaign")
        top = eligible[:quota["top"]]
        others = eligible[quota["top"]:]
        rng = np.random.default_rng(campaign["specification"].get("design_seed", 0) + index + 1)
        exploratory = rng.choice(others, quota.get("explore", 0), replace=False).tolist()
        selected += top + exploratory
        reasons.update({name: "top_score" for name in top})
        reasons.update({name: "exploration" for name in exploratory})
        emit_stage(campaign, folder, index + 1, selected)
    (folder / f"stage_{index:02d}_selection.json").write_text(json.dumps(dict(
        stage=index, next_stage=index + 1 if index + 1 < len(campaign["stages"]) else None,
        selected=reasons if index + 1 < len(campaign["stages"]) else {},
        sources=manifests), indent=2, allow_nan=False) + "\n")
    print(f"Ranked {len(rows)} runs: {folder / f'stage_{index:02d}_ranking.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    init = subs.add_parser("init")
    init.add_argument("specification", type=Path)
    init.add_argument("output", type=Path)
    rank = subs.add_parser("advance")
    rank.add_argument("campaign", type=Path)
    rank.add_argument("--stage", type=int, required=True)
    args = parser.parse_args()
    try:
        if args.command == "init":
            initialize(args.specification, args.output)
        else:
            advance(args.campaign, args.stage)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
