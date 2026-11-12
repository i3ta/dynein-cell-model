"""Create matched runs on a 22-degree crossed collagen pattern."""

from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "run" / "other-experiments" / "2_5m-nuc"
DESTINATION = ROOT / "run" / "cross22"

# The paper reports a roughly 56 um control-cell length. The initial cell mask
# is 501 pixels long, giving an approximate physical scale for this experiment.
UM_PER_PIXEL = 56.0 / 501.0
LANE_WIDTH_PX = 1.0 / UM_PER_PIXEL
LANE_PITCH_PX = 15.0 / UM_PER_PIXEL
ANGLE_RAD = np.deg2rad(22.0)

VARIANTS = {
    "baseline": (500000, {}),
    "act_slope_0_20": (500000, {"act_slope": "0.2"}),
    "dyn_basal_0_50": (100000, {"dyn_basal": "0.5"}),
    "adh_frac_0_06": (500000, {"adh_frac": "0.06"}),
    "act_slope_0_20_adh_frac_0_06": (
        500000, {"act_slope": "0.2", "adh_frac": "0.06"}
    ),
}


def periodic_distance(distance: np.ndarray, pitch: float) -> np.ndarray:
    """Distance to the nearest parallel lane center in pixel coordinates."""
    return (distance + pitch / 2.0) % pitch - pitch / 2.0


def make_environment(rows: int, cols: int) -> Image.Image:
    y, x = np.indices((rows, cols), dtype=np.float64)
    cx, cy = (cols - 1) // 2, rows // 2

    # One family is vertical to align with the existing starting cell. The
    # second is rotated by 22 degrees. Pitch is perpendicular to each family.
    vertical = x - cx
    crossed = (x - cx) * np.cos(ANGLE_RAD) - (y - cy) * np.sin(ANGLE_RAD)
    on_vertical = np.abs(periodic_distance(vertical, LANE_PITCH_PX)) < LANE_WIDTH_PX / 2
    on_crossed = np.abs(periodic_distance(crossed, LANE_PITCH_PX)) < LANE_WIDTH_PX / 2
    pixels = np.where(on_vertical | on_crossed, 255, 0).astype(np.uint8)
    return Image.fromarray(pixels)


def main() -> None:
    output_files = ("results.h5", "anim.gif", "fig1.png", "nuc_evol.png")
    completed = [
        name for name in VARIANTS
        if any((DESTINATION / name / filename).exists() for filename in output_files)
    ]
    if completed:
        raise FileExistsError(f"Refusing to replace inputs for runs with outputs: {completed}")

    config = (SOURCE / "config.yaml").read_text()
    rows = int(re.search(r"^sim_rows: (\d+)$", config, re.MULTILINE).group(1))
    cols = int(re.search(r"^sim_cols: (\d+)$", config, re.MULTILINE).group(1))
    environment = make_environment(rows, cols)

    for name, (num_iters, changes) in VARIANTS.items():
        run_dir = DESTINATION / name
        run_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("cell.png", "A.png", "AC.png", "I.png", "IC.png"):
            shutil.copy2(SOURCE / filename, run_dir / filename)
        environment.save(run_dir / "env.png")

        # Explicitly match the AC feedback strength to A for the new runs.
        variant_config = re.sub(r"^s2_c: .*\n?", "", config, flags=re.MULTILINE)
        variant_config = variant_config.rstrip() + "\ns2_c: 0.2\n"
        for key, value in {"num_iters": str(num_iters), **changes}.items():
            variant_config, count = re.subn(
                rf"^{re.escape(key)}: .*?$", f"{key}: {value}",
                variant_config, count=1, flags=re.MULTILINE,
            )
            if count != 1:
                raise ValueError(f"Expected exactly one {key} setting")
        (run_dir / "config.yaml").write_text(variant_config)


if __name__ == "__main__":
    main()
