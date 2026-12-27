import math
import unittest

import numpy as np
from scipy.stats import t

from simulate import POPULATIONS, bootstrap_interval, covered, scenario, summarize, t_interval


class SimulationTests(unittest.TestCase):
    def test_known_means(self):
        self.assertEqual(POPULATIONS["normal"][1], 0)
        self.assertAlmostEqual(POPULATIONS["lognormal"][1], math.exp(0.5))

    def test_reference_quantile(self):
        self.assertAlmostEqual(t.ppf(0.975, 9), 2.26215716, places=8)

    def test_t_interval_matches_manual_formula(self):
        x = np.array([[1, 2, 3]], dtype=float)
        width = 4.302652729696142 / math.sqrt(3)
        np.testing.assert_allclose(t_interval(x), [[2 - width, 2 + width]])

    def test_constant_samples_have_point_intervals(self):
        x = np.full((2, 4), 7.0)
        np.testing.assert_array_equal(t_interval(x), [[7, 7], [7, 7]])
        np.testing.assert_array_equal(bootstrap_interval(x, np.random.default_rng(4), 99), [[7, 7], [7, 7]])

    def test_small_alpha_matches_analytic_cauchy_tail(self):
        # df=1 Student-t has a Cauchy tail. For [0,2], standard error is 1.
        x = np.array([[0.0, 2.0], [7.0, 7.0]])
        for alpha in (0.01, 1e-15, 1e-16, 1e-20, 1e-50):
            expected = 1 / math.tan(math.pi * alpha / 2)
            actual = t_interval(x, alpha)
            self.assertTrue(np.isfinite(actual).all())
            self.assertTrue(math.isclose((actual[0,1]-actual[0,0])/2, expected, rel_tol=1e-12))
            np.testing.assert_array_equal(actual[1], [7.0, 7.0])

    def test_small_alpha_df9_tail_and_unresolved_probability(self):
        x = np.arange(10, dtype=float).reshape(1,10)
        se = x.std(ddof=1) / math.sqrt(x.shape[1])
        for alpha in (1e-15, 1e-16, 1e-20, 1e-100):
            actual = t_interval(x, alpha)
            critical = (actual[0,1]-actual[0,0])/(2*se)
            self.assertTrue(math.isclose(t.sf(critical,9),alpha/2,rel_tol=1e-7))
        # Very remote but representable tail probabilities may be unresolved
        # by a given numerical backend. Either certify the returned tail or
        # explicitly reject it, never emit an infinite/NaN interval.
        alpha = 1e-300
        try:
            remote = t_interval(x, alpha)
        except ValueError as error:
            self.assertIn("not numerically resolved", str(error))
        else:
            self.assertTrue(np.isfinite(remote).all())
            critical = (remote[0,1]-remote[0,0])/(2*se)
            self.assertTrue(math.isclose(t.sf(critical,9),alpha/2,rel_tol=1e-7))
        with self.assertRaisesRegex(ValueError, "half-tail"):
            t_interval(x, math.nextafter(0.0,1.0))
        # A zero-variance row remains a point interval even at that level.
        np.testing.assert_array_equal(t_interval(np.full((1,10),3.0),math.nextafter(0.0,1.0)),[[3,3]])

    def test_bootstrap_matches_independent_index_calculation(self):
        x = np.array([[0.0, 2.0, 5.0]])
        rng = np.random.default_rng(55)
        indices = rng.integers(0, 3, (1, 99, 3), dtype=np.int64)
        means = np.array([sum(x[0, j] for j in r) / 3 for r in indices[0]])
        expected = np.quantile(means, [.025, .975], method="linear")
        np.testing.assert_allclose(
            bootstrap_interval(x, np.random.default_rng(55), 99)[0], expected
        )

    def test_same_seed_and_batch_invariant(self):
        _, a = scenario("lognormal", 10, 20, 99, 44, batch=2)
        _, b = scenario("lognormal", 10, 20, 99, 44, batch=7)
        for method in a:
            np.testing.assert_array_equal(a[method], b[method])

    def test_coverage_and_length_bounds(self):
        truth, intervals = scenario("normal", 10, 100, 99, 22)
        for values in intervals.values():
            self.assertTrue(np.isfinite(values).all())
            s = summarize(values, truth)
            self.assertTrue(0 <= s["mc95_lower"] <= s["coverage"] <= s["mc95_upper"] <= 1)
            self.assertTrue(s["mean_length"] >= 0 and s["median_length"] >= 0)
        np.testing.assert_array_equal(covered(np.array([[0, 1], [1, 2], [2, 3]]), 1), [True, True, False])

    def test_invalid_samples_and_parameters(self):
        for value in (np.array([[1]]), np.array([[1, np.nan]]), np.array([1, 2])):
            with self.assertRaises(ValueError):
                t_interval(value)
            with self.assertRaises(ValueError):
                bootstrap_interval(value, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            bootstrap_interval(np.array([[1, 2]]), np.random.default_rng(1), 1)
        with self.assertRaises(ValueError):
            t_interval(np.array([[1, 2]]), 0)
        with self.assertRaises(ValueError):
            scenario("invalid", 10, 2, 9, 1)


if __name__ == "__main__":
    unittest.main()
