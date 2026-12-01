import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ml_metrics as mm  # noqa: E402
import sql_exercises as sq  # noqa: E402
import stats_tools as st  # noqa: E402


class StatsTests(unittest.TestCase):
    def test_ztest_significant(self):
        z, p = st.two_proportion_ztest(1000, 10000, 1100, 10000)
        self.assertGreater(z, 2.3)
        self.assertLess(p, 0.05)

    def test_ztest_null(self):
        z, p = st.two_proportion_ztest(500, 5000, 500, 5000)
        self.assertEqual(z, 0)
        self.assertAlmostEqual(p, 1.0)

    def test_sample_size(self):
        n = st.sample_size_per_group(0.10, 0.01)
        self.assertTrue(14000 < n < 15500, n)
        # halving the effect roughly quadruples the sample
        self.assertGreater(st.sample_size_per_group(0.10, 0.005), 3.5 * n)

    def test_srm(self):
        self.assertGreater(st.srm_chi_square(5000, 5030), 0.05)
        self.assertLess(st.srm_chi_square(5000, 5400), 0.001)

    def test_bootstrap_contains_mean(self):
        vals = [float(x) for x in range(1, 101)]
        lo, hi = st.bootstrap_ci(vals)
        self.assertLess(lo, 50.5)
        self.assertGreater(hi, 50.5)

    def test_bayes(self):
        # 1% prevalence, 99% sensitivity, 5% false positives -> about 16.7%
        self.assertAlmostEqual(st.bayes_posterior(0.01, 0.99, 0.05), 0.1667, places=3)

    def test_reservoir(self):
        sample = st.reservoir_sample(range(1000), 10, seed=1)
        self.assertEqual(len(sample), 10)
        self.assertEqual(len(set(sample)), 10)


class MetricTests(unittest.TestCase):
    def test_prf(self):
        p, r, f = mm.precision_recall_f1([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 2 / 3)
        self.assertAlmostEqual(f, 2 / 3)

    def test_auc(self):
        self.assertEqual(mm.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(mm.roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(mm.roc_auc([0, 1], [0.1, 0.9]), 1.0)

    def test_log_loss(self):
        self.assertLess(mm.log_loss([1, 0], [0.9, 0.1]), mm.log_loss([1, 0], [0.6, 0.4]))

    def test_kmeans(self):
        centers = mm.kmeans_1d([1, 2, 3, 10, 11, 12], 2)
        self.assertEqual(sorted(centers), [2.0, 11.0])


class SqlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = sq.connect()

    def q(self, name):
        return sq.run(name, self.con)

    def test_second_highest(self):
        self.assertEqual(self.q("second_highest_salary"), [(150,)])

    def test_top2(self):
        rows = self.q("top2_per_dept")
        eng = [r for r in rows if r[0] == "eng"]
        self.assertEqual([r[1] for r in eng], ["Ana", "Bo", "Cy"])  # tie at 150 kept
        self.assertEqual(len([r for r in rows if r[0] == "ops"]), 1)

    def test_retention(self):
        self.assertEqual(self.q("day1_retention"), [("2026-01-01", 2, 0.5), ("2026-01-02", 2, 0.5)])

    def test_streak(self):
        self.assertEqual(self.q("longest_streak"), [(1, 3), (2, 1), (3, 2), (4, 1)])

    def test_running(self):
        rows = self.q("running_and_rolling")
        self.assertEqual(rows[-1][2], 200.0)
        self.assertEqual(rows[2], ("2026-01-03", 50.0, 115.0, 38.33))

    def test_funnel(self):
        self.assertEqual(self.q("funnel_conversion"), [(4, 3, 2, 0.5)])

    def test_first_order(self):
        self.assertEqual(self.q("first_order_and_gap"),
                         [(1, "2026-01-01", 1), (2, "2026-01-02", 5), (3, "2026-01-03", 1), (4, "2026-01-05", None)])

    def test_median(self):
        self.assertEqual(self.q("median_order"), [(22.5,)])

    def test_having(self):
        self.assertEqual(self.q("repeat_small_spenders"), [(1,), (2,)])


if __name__ == "__main__":
    unittest.main()
