"""Run with: uv run python -m unittest discover -s tests -p test_polarity_edges.py"""

import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_polarity_edges import analyze, coords, interval, polarity, smooth
from analyze_ac_boundary import inner_boundary


def geometry(cell, nuc, adh):
    cp, np_ = coords(cell), coords(nuc)
    return dict(cell=cell, nuc=nuc, adh=adh, cp=cp, np=np_,
                center=cp.mean(axis=0), nucleus=np_.mean(axis=0),
                edge=coords(inner_boundary(cell)))


class PolarityEdgesTest(unittest.TestCase):
    def test_plot_smoothing_does_not_bridge_missing_directions_or_flips(self):
        np.testing.assert_allclose(smooth([1, 1, np.nan, -1, -1], 5), [1, 1, np.nan, -1, -1])
        np.testing.assert_allclose(smooth([1, 1, -1, -1], 5, [False, False, True, False]), [1, 1, -1, -1])

    def setUp(self):
        self.cell = np.zeros((25, 25), dtype=bool)
        self.cell[5:15, 8:16] = True
        self.nuc = np.zeros_like(self.cell)
        self.nuc[8:11, 10:13] = True
        self.adh = np.zeros_like(self.cell)
        self.adh[6, 10] = self.adh[13, 10] = True

    def test_translation_advances_both_edges_and_nucleus(self):
        before = geometry(self.cell, self.nuc, self.adh)
        after = geometry(*(np.roll(mask, 2, axis=0) for mask in (self.cell, self.nuc, self.adh)))
        r = interval(before, after, np.array([1., 0.]), 0.02, 1000)
        for key in ("front", "rear", "cell", "nuc"):
            self.assertAlmostEqual(r[f"{key}_advance_px_per_1000_steps"], 2)
        self.assertEqual(r["front_gained_pixels"], 16)
        self.assertEqual(r["rear_lost_pixels"], 16)

    def test_uniform_signal_is_not_polarized_in_asymmetric_cytosol(self):
        domain = self.cell & ~self.nuc
        axis, strength = polarity(np.full(self.cell.shape, 0.2), domain, 0.1, 0.05)
        self.assertLess(strength, 1e-12)
        self.assertTrue(np.isnan(axis).all())
        axis, strength = polarity(np.full(self.cell.shape, 0.09), domain, 0.1, 0.05)
        self.assertEqual(strength, 0)
        self.assertTrue(np.isnan(axis).all())

    def test_polarity_flip_does_not_create_edge_motion_or_swap_old_adhesions(self):
        rr, _ = np.indices(self.cell.shape)
        gradient = self.cell * (0.1 + 0.05 * rr)
        reverse = self.cell * (1.3 - 0.05 * rr)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.h5"
            with h5py.File(path, "w") as f:
                f["t"] = [0, 1000, 2000]
                # Fourth frame models the writer's reserved, unused storage.
                f["cell"] = np.stack([self.cell] * 3 + [np.zeros_like(self.cell)])
                f["nuc"] = np.stack([self.nuc] * 3 + [np.zeros_like(self.nuc)])
                adh_after = self.adh.copy()
                adh_after[6, 10] = False
                f["adh"] = np.stack([self.adh, adh_after, adh_after, adh_after])
                f["A"] = np.stack([gradient, reverse, reverse, reverse])
                ac = np.where(self.cell & ~self.nuc, 0.2, 0.)
                f["AC"] = np.stack([ac] * 4)
                f.attrs["initial_s2_c"] = 0.1
            records, meta = analyze(path)
        self.assertEqual(len(records), 3)
        self.assertEqual(meta["initial_s2_c"], 0.1)
        self.assertGreater(records[1]["A_turn_deg"], 179)
        for key in ("front", "rear", "cell", "nuc"):
            self.assertEqual(records[1][f"A_{key}_advance_px_per_1000_steps"], 0)
        self.assertEqual(records[1]["A_rear_adh_sites_lost"], 1)
        self.assertEqual(records[1]["A_front_adh_sites_lost"], 0)
        self.assertEqual(records[1]["A_rear_adh_lost_fraction"], 1)
        self.assertEqual(records[1]["AC_valid"], 0)
        self.assertTrue(np.isnan(records[1]["AC_rear_advance_px_per_1000_steps"]))


if __name__ == "__main__":
    unittest.main()
