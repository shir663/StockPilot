import unittest

import numpy as np
import pandas as pd

from pipeline import OUT, inventory, measure, samples, simulate


class Supply(unittest.TestCase):
    def test_no_future_information(self):
        d = simulate()
        before = samples(d, [784])
        d.loc[d.day >= 784, "units"] = 9876
        after = samples(d, [784])
        pd.testing.assert_frame_equal(
            before.drop(columns="actual"), after.drop(columns="actual")
        )

    def test_policy(self):
        a = inventory(100, [-20, 10, 20], 70, 0, 12)
        self.assertEqual(a["order"], 60)
        self.assertEqual(a["after_risk"], 0.0)
        self.assertEqual(inventory(100, [0], 150, 0, 6)["order"], 0)
        with self.assertRaises(ValueError):
            inventory(1, [1], 0, 0, 0)

    def test_backtest(self):
        df = pd.read_csv(OUT / "backtest.csv")
        self.assertEqual(len(df), 8 * 14 * 4)
        self.assertFalse(df.duplicated(["origin", "product", "horizon"]).any())
        self.assertTrue(np.isfinite(measure(df.actual, df.forecast)["wape"]))
