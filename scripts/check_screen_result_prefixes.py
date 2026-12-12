"""List shorter pilot-screen HDF5 files whose saved data exist in a longer run."""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def identical_prefix(short_path, long_path):
    with h5py.File(short_path, "r") as short, h5py.File(long_path, "r") as long:
        if set(short) != set(long) or "t" not in short:
            return False
        # The configured horizon is the expected metadata difference.
        keys = set(short.attrs) - {"configured_num_iters"}
        if keys != set(long.attrs) - {"configured_num_iters"}:
            return False
        if any(not np.array_equal(short.attrs[key], long.attrs[key]) for key in keys):
            return False
        frames = len(short["t"])
        if not frames or frames >= len(long["t"]):
            return False
        for key in sorted(short):
            earlier, later = short[key], long[key]
            if (
                not isinstance(earlier, h5py.Dataset) or not isinstance(later, h5py.Dataset)
                or earlier.shape is None or later.shape is None
                or not earlier.ndim or not later.ndim
                or earlier.shape != (frames, *later.shape[1:])
                or later.shape[0] != len(long["t"])
                or earlier.dtype != later.dtype
            ):
                return False
            if any(earlier[i].tobytes() != later[i].tobytes() for i in range(frames)):
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="Completed campaign, such as results/migration-screen/pilot-01")
    args = parser.parse_args()
    if not (args.campaign / "stage_02_ranking.csv").is_file():
        parser.error("Expected a completed three-stage campaign with stage_02_ranking.csv.")
    matches = 0
    for stage in (0, 1):
        for short in sorted((args.campaign / f"stage_{stage:02d}" / "runs").glob("*/results.h5")):
            longer = next((
                path for index in range(2, stage, -1)
                if (path := args.campaign / f"stage_{index:02d}" / "runs"
                    / short.parent.name / "results.h5").is_file()
            ), None)
            if longer is None:
                continue
            try:
                same = identical_prefix(short, longer)
            except (OSError, TypeError, ValueError) as exc:
                print(f"Keeping {short}: {exc}", file=sys.stderr)
                continue
            if same:
                print(short)
                matches += 1
            else:
                print(f"Keeping {short}: saved data differ from {longer}", file=sys.stderr)
    print(f"{matches} verified shorter copies. No files removed.", file=sys.stderr)


if __name__ == "__main__":
    main()
