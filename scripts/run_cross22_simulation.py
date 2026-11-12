"""Stage a Cross22 simulation and publish its outputs after validation."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import h5py
import yaml

from create_cross22_experiments import make_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("overrides", type=json.loads)
    parser.add_argument("masks", type=Path, nargs="+")
    args = parser.parse_args()

    settings = yaml.safe_load(args.base_config.read_text())
    settings.update(args.overrides)
    run_dir = args.results.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".simulate-", dir=run_dir) as directory:
        stage = Path(directory)
        for mask in args.masks:
            shutil.copyfile(mask, stage / mask.name)
        (stage / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        make_environment(settings["sim_rows"], settings["sim_cols"]).save(stage / "env.png")
        subprocess.run([str(args.simulator.resolve()), str(stage.resolve())], check=True)

        expected = 1 + settings["num_iters"] // settings["save_t"]
        with h5py.File(stage / "results.h5", "r") as saved:
            datasets = ("t", "cell", "nuc", "A", "AC", "adh")
            if any(name not in saved or len(saved[name]) != expected for name in datasets):
                raise ValueError(f"Expected {expected} saved frames in each required HDF5 dataset")

        (stage / "config.yaml").replace(run_dir / "config.yaml")
        (stage / "env.png").replace(run_dir / "env.png")
        (stage / "results.h5").replace(args.results)


if __name__ == "__main__":
    main()
