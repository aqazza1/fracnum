"""Fractional relaxation D^a y = -y, y(0) = 1: numerical vs exact E_a(-t^a)."""
import numpy as np
from fracnum import mittag_leffler, solve_caputo_abm

for a in (0.5, 0.8, 1.0):
    t, y = solve_caputo_abm(lambda t, y: -y, a, [1.0], 5.0, 500)
    err = np.max(np.abs(y - mittag_leffler(a, 1, -t**a)))
    print(f"alpha={a}: max error on [0,5] with N=500 is {err:.2e}")
