import math
import unittest

import numpy as np

from fracnum import caputo_l1, gl_derivative, mittag_leffler, solve_caputo_abm


class TestMittagLeffler(unittest.TestCase):
    def test_exponential(self):
        z = np.linspace(-5, 5, 11)
        np.testing.assert_allclose(mittag_leffler(1, 1, z), np.exp(z), rtol=1e-12)

    def test_cosine(self):
        z = np.linspace(0, 3, 11)
        np.testing.assert_allclose(mittag_leffler(2, 1, -z**2), np.cos(z), atol=1e-10)

    def test_half_order_erfc(self):
        z = np.array([-2.0, -0.5, 0.0, 0.7, 1.5])
        ref = np.array([math.exp(x * x) * math.erfc(-x) for x in z])
        np.testing.assert_allclose(mittag_leffler(0.5, 1, z), ref, rtol=1e-9)

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            mittag_leffler(0.5, 1, -20.0)


class TestDerivatives(unittest.TestCase):
    def test_gl_power_function(self):
        h, n, a = 1e-3, 1001, 0.5
        t = h * np.arange(n)
        exact = math.gamma(3) / math.gamma(3 - a) * t ** (2 - a)
        err = np.max(np.abs(gl_derivative(t**2, a, h) - exact))
        self.assertLess(err, 2e-3)

    def test_caputo_l1_order(self):
        a = 0.6
        errs = []
        for n in (50, 100, 200):
            h = 1.0 / n
            t = h * np.arange(n + 1)
            exact = math.gamma(3) / math.gamma(3 - a) * t ** (2 - a)
            errs.append(np.max(np.abs(caputo_l1(t**2, a, h) - exact)))
        rate = math.log(errs[0] / errs[1], 2)
        self.assertGreater(rate, 2 - a - 0.15)

    def test_caputo_constant_is_zero(self):
        np.testing.assert_array_equal(caputo_l1(np.ones(20), 0.4, 0.1), np.zeros(20))


class TestSolver(unittest.TestCase):
    def test_relaxation_matches_mittag_leffler(self):
        for a in (0.5, 0.8, 1.0, 1.5):
            y0 = [1.0] if a <= 1 else [1.0, 0.0]
            t, y = solve_caputo_abm(lambda t, y: -y, a, y0, 2.0, 400)
            ref = mittag_leffler(a, 1, -t**a)
            self.assertLess(np.max(np.abs(y - ref)), 5e-3, msg=f"alpha={a}")

    def test_smooth_solution_converges(self):
        # D^a y = Gamma(3)/Gamma(3-a) t^(2-a) - y + t^2, y(0)=0 has y = t^2
        a = 0.7
        f = lambda t, y: math.gamma(3) / math.gamma(3 - a) * t ** (2 - a) - y + t**2
        errs = []
        for n in (40, 80, 160):
            t, y = solve_caputo_abm(f, a, [0.0], 1.0, n)
            errs.append(np.max(np.abs(y - t**2)))
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[1], errs[0])
        self.assertGreater(math.log(errs[1] / errs[2], 2), 1.2)

    def test_bad_initial_conditions(self):
        with self.assertRaises(ValueError):
            solve_caputo_abm(lambda t, y: y, 1.5, [1.0], 1.0, 10)


if __name__ == "__main__":
    unittest.main()
