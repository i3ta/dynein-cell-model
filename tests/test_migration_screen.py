"""Synthetic behavioral and end-to-end screening checks; no costly simulation."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_migration import score
from screen_migration import advance, initialize


def trajectory(path, offsets, nuclear=None, elongation=False):
    cells, nuclei = [], []
    for i, offset in enumerate(offsets):
        cell = np.zeros((80, 40), dtype=np.uint8)
        cell[20 + (0 if elongation else offset):40 + offset, 12:28] = 1
        nuc = np.zeros_like(cell)
        n = (nuclear if nuclear is not None else offsets)[i]
        nuc[27 + n:32 + n, 18:22] = 1
        cells.append(cell)
        nuclei.append(nuc)
    with h5py.File(path, "w") as f:
        f["t"] = np.arange(len(offsets)) * 1000
        f["cell"] = np.stack(cells)
        f["nuc"] = np.stack(nuclei)


class MigrationScoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "results.h5"

    def evaluate(self, offsets, **kwargs):
        trajectory(self.path, offsets, **kwargs)
        return score(self.path, window_steps=1000, axis_degrees=0)[0]

    def test_translation_beats_shuttling_and_nuclear_motion(self):
        moving = self.evaluate([0, 2, 4, 6, 8])
        shuttle = self.evaluate([0, 2, 4, 2, 0])
        nuclear = self.evaluate([0, 0, 0, 0, 0], nuclear=[0, 1, 2, 1, 0])
        self.assertAlmostEqual(moving["score"], 100)
        self.assertEqual(moving["longest_coordinated_windows"], 4)
        self.assertEqual(shuttle["score"], 0)
        self.assertEqual(shuttle["reversals"], 1)
        self.assertEqual(shuttle["longest_coordinated_windows"], 2)
        self.assertEqual(nuclear["score"], 0)

    def test_extension_without_rear_release_gets_no_coordination_credit(self):
        summary = self.evaluate([0, 2, 4, 6], elongation=True)
        self.assertGreater(summary["net_displacement_px"], 0)
        self.assertEqual(summary["coordinated_fraction"], 0)

    def test_reversal_across_pause_is_counted_and_direction_is_symmetric(self):
        forward = self.evaluate([0, 2, 4])
        reverse = self.evaluate([4, 2, 0])
        self.assertAlmostEqual(forward["score"], reverse["score"])
        paused = self.evaluate([0, 2, 2, 2, 0])
        self.assertEqual(paused["reversals"], 1)
        self.assertEqual(paused["paused_fraction"], 0.5)

    def test_horizon_does_not_leak_later_reversal(self):
        trajectory(self.path, [0, 2, 4, 2, 0])
        early = score(self.path, window_steps=1000, axis_degrees=0, horizon=2000)[0]
        full = score(self.path, window_steps=1000, axis_degrees=0)[0]
        self.assertEqual(early["score"], 100)
        self.assertEqual(full["score"], 0)
        with self.assertRaisesRegex(ValueError, "saved steps"):
            score(self.path, horizon=1500)

    def test_incomplete_windows_border_and_invalid_masks(self):
        trajectory(self.path, [0, 1, 2, 3])
        summary = score(self.path, window_steps=2000)[0]
        self.assertFalse(summary["eligible"])
        self.assertIsNone(summary["score"])
        self.assertEqual(summary["discarded_tail_steps"], 1000)
        with h5py.File(self.path, "a") as f:
            f["cell"][0, 0, 0] = 1
        self.assertFalse(score(self.path, window_steps=1000)[0]["eligible"])
        with h5py.File(self.path, "a") as f:
            f["nuc"][0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "outside cell"):
            score(self.path, window_steps=1000)


class ScreeningIntegrationTest(unittest.TestCase):
    def test_campaign_generation_promotion_provenance_and_snakemake(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = yaml.safe_load((ROOT / "experiments/migration_screen.yaml").read_text())
            spec["samples"] = 4
            spec["fixed"]["save_t"] = 1000
            spec["scoring"].update(window_steps=1000, axis_degrees=0)
            spec["stages"] = [{"steps": 4000}, {"steps": 6000, "top": 1, "explore": 1}]
            spec_path = directory / "spec.yaml"
            spec_path.write_text(yaml.safe_dump(spec))
            folder = directory / "campaign"
            initialize(spec_path, folder)
            campaign = json.loads((folder / "campaign.json").read_text())
            config_path = folder / "stage_00.yaml"
            config = yaml.safe_load(config_path.read_text())
            self.assertEqual(len(config["screening_runs"]), 5)
            frozen_candidates = copy.deepcopy(campaign["candidates"])
            for name in config["screening_runs"]:
                run = Path(config["output_root"]) / name
                run.mkdir(parents=True)
                trajectory(run / "results.h5", [0, 2, 4, 6, 8])
                actual = config["runs"][name]
                (run / "config.yaml").write_text(yaml.safe_dump(actual))
                with h5py.File(run / "results.h5", "a") as f:
                    for key, value in dict(initial_seed=actual["seed"], configured_num_iters=4000,
                                           initial_save_t=1000, initial_s2=actual["s2"],
                                           initial_s2_c=actual["s2_c"], initial_diffusion_backend=actual["diffusion_backend"]).items():
                        f.attrs[key] = value
            advance(folder, 0)
            next_config = yaml.safe_load((folder / "stage_01.yaml").read_text())
            self.assertEqual(len(next_config["screening_runs"]), 3)
            selection = json.loads((folder / "stage_00_selection.json").read_text())["selected"]
            self.assertEqual(set(selection.values()), {"reference", "top_score", "exploration"})
            self.assertEqual(campaign["candidates"], frozen_candidates)
            self.assertEqual(next_config["runs"]["screen_reference"]["num_iters"], 6000)
            # Import mode proves scoring outputs can be generated without a
            # build, CUDA, or any simulation, even with the real workflow.
            target = str(Path(config["output_root"]) / "screen_000/diagnostics/scoring/summary.csv")
            runtime_cache = directory / "source-cache"
            runtime_cache.mkdir()
            report = subprocess.run([sys.executable, "-m", "snakemake", "--runtime-source-cache-path", str(runtime_cache), "--cores", "1", target,
                                     "--configfile", str(config_path), "--config",
                                     "existing_results=" + config["output_root"],
                                     "--forcerun", "migration_score"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(report.returncode, 0, report.stdout + report.stderr)
            # A generated next stage can be planned, selecting only its runs.
            dry = subprocess.run([sys.executable, "-m", "snakemake", "--runtime-source-cache-path", str(runtime_cache), "--cores", "4", "screening", "--dry-run",
                                  "--configfile", str(folder / "stage_01.yaml")], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
            self.assertIn("screen_reference", dry.stdout + dry.stderr)
            # Edited run provenance must fail rather than enter the ranking.
            first = Path(config["output_root"]) / "screen_000/results.h5"
            with h5py.File(first, "a") as f:
                f.attrs["initial_s2_c"] = 999
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                advance(folder, 0)


if __name__ == "__main__":
    unittest.main()
