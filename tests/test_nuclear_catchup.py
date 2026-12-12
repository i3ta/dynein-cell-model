"""Synthetic tests of cap geometry, preparation and paired HDF5 validation."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nuclear_catchup import analyze, features, prepare


class CatchupTest(unittest.TestCase):
    def geometry(self, shift=0):
        cell = np.zeros((30, 20), dtype=bool)
        cell[4:26, 5:15] = True
        nuc = np.zeros_like(cell)
        nuc[10 + shift:14 + shift, 8:12] = True
        ac = np.zeros(cell.shape)
        ac[18:25, 6:14] = 0.7
        ac[nuc] = 0
        return cell, nuc, cell.astype(float) * 0.2, ac

    def test_front_cap_and_clearance_shrink_when_nucleus_catches_up(self):
        args = (np.array([1., 0.]), 0.1, 0.05, 0.02)
        before = features(*self.geometry(), *args)
        after = features(*self.geometry(8), *args)
        self.assertLess(after["front_clearance_px"], before["front_clearance_px"])
        self.assertLess(after["front_active_pixels"], before["front_active_pixels"])
        self.assertLess(after["front_excess_mass"], before["front_excess_mass"])
        self.assertGreater(after["AC_strength"], 0.05)

    def test_missing_patch_is_not_reported_as_contact(self):
        cell, nuc, a, ac = self.geometry()
        ac[:] = 0
        row = features(cell, nuc, a, ac, np.array([1., 0.]), .1, .05, .02)
        self.assertEqual(row["front_active_pixels"], 0)
        self.assertEqual(row["front_excess_mass"], 0)
        self.assertTrue(np.isnan(row["active_nucleus_nearest_px"]))
        self.assertTrue(np.isnan(row["AC_direction_cosine"]))

    def test_prepare_and_analyze_matched_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            from screen_migration import merge
            workflow = merge(yaml.safe_load(Path("experiments/cross22.yaml").read_text()),
                             yaml.safe_load(Path("experiments/cross22-cuda.yaml").read_text()))
            base = merge(yaml.safe_load((Path(workflow["base_run"]) / "config.yaml").read_text()), workflow["defaults"])
            original = dict(workflow=workflow, candidates={"screen_005": base})
            campaign = folder / "campaign.json"
            campaign.write_text(json.dumps(original))
            config_path = folder / "test.yaml"
            config = prepare(campaign, config_path, folder / "results", steps=4000, start=2000, save=1000)
            self.assertEqual(len(config["nuclear_test"]["runs"]), 3)
            with self.assertRaises(FileExistsError):
                prepare(campaign, config_path, folder / "results")
            for name in config["nuclear_test"]["runs"]:
                settings = config["runs"][name]
                run = Path(config["output_root"]) / name
                run.mkdir(parents=True)
                (run / "config.yaml").write_text(yaml.safe_dump(settings))
                mobility = settings["nuc_mobility"]
                arrays = [self.geometry(0 if i <= 2 or mobility == 0 else i - 2) for i in range(5)]
                with h5py.File(run / "results.h5", "w") as f:
                    f["t"] = np.arange(5) * 1000
                    for j, key in enumerate(["cell", "nuc", "A", "AC"]):
                        f[key] = np.stack([frame[j] for frame in arrays])
                    for key in ("I", "IC", "F", "adh", "k0_adh"):
                        f[key] = np.zeros((5, 30, 20))
                    for key, value in dict(initial_nuc_mobility=mobility, initial_nuc_mobility_start=2000,
                                           initial_seed=0, configured_num_iters=4000, initial_save_t=1000,
                                           initial_s2=settings["s2"], initial_s2_c=settings["s2_c"],
                                           initial_diffusion_backend=settings["diffusion_backend"]).items():
                        f.attrs[key] = value
            output = folder / "analysis"
            summary = analyze(config, output)
            self.assertEqual(len(summary), 3)
            self.assertTrue((output / "comparison.png").exists())
            frozen = next(s for s in summary if s["mobility"] == 0)
            self.assertEqual(frozen["nuc_advance_px"], 0)
            # Real workflow planning must schedule exactly three simulations.
            cache = folder / "cache"
            cache.mkdir()
            result = subprocess.run([sys.executable, "-m", "snakemake", "--cores", "4", "nuclear_catchup", "-n",
                                     "--configfile", str(config_path), "--runtime-source-cache-path", str(cache)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("nuclear_catchup", result.stdout)
            bad = copy.deepcopy(config)
            bad["runs"][bad["nuclear_test"]["runs"][1]]["dyn_basal"] = .5
            with self.assertRaisesRegex(ValueError, "Uncontrolled parameter"):
                analyze(bad, folder / "bad")
            fixed_name = next(n for n in config["nuclear_test"]["runs"] if config["runs"][n]["nuc_mobility"] == 0)
            with h5py.File(Path(config["output_root"]) / fixed_name / "results.h5", "a") as f:
                f["nuc"][4] = self.geometry(1)[1]
            with self.assertRaisesRegex(ValueError, "Fixed nucleus moved"):
                analyze(config, folder / "bad")


if __name__ == "__main__":
    unittest.main()
