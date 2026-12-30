"""Fast checks on the reference records and fitting conventions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fitting
import simulation_tables


class ReplicationTests(unittest.TestCase):
    def test_missing_status(self):
        records = simulation_tables.load_study(ROOT / "data")
        for record in records.values():
            self.assertEqual(record["convergence"]["X-GMM+Huber"], [None] * 500)

    def test_label_switch(self):
        slopes = np.array([[0., 1.], [2., 3.]])
        self.assertEqual(fitting.minority_slope_error(slopes[::-1], slopes), 0.)

    def test_score_sign_and_aliases(self):
        start = (np.full(2, .5), np.zeros((2, 1)), np.zeros((2, 1)),
                 np.zeros(2), np.zeros((2, 1)), np.zeros(2))
        with patch.object(fitting.mn, "mixed_norm_objective_and_grad",
                          side_effect=lambda x, *args, **kw: (2., np.zeros_like(x))):
            result = fitting.fit_mn_direct(np.ones((2, 1)), np.zeros(2),
                                           start, 2, .1, .2, None, None)
        self.assertEqual(result["objective"], -2.)
        self.assertEqual(result["obj"], 2.)
        self.assertEqual(result["runtime_sec"], result["time_s"])
        self.assertEqual(result["n_iter"], result["nit"])
