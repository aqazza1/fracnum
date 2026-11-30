"""Solvers for Caputo fractional ODEs."""

import math

import numpy as np


def solve_caputo_abm(f, alpha, y0, T, N):
    """Adams-Bashforth-Moulton predictor-corrector for D^alpha y = f(t, y).

    Caputo derivative of order alpha > 0, y^{(k)}(0) = y0[k] for k < ceil(alpha),
    scalar y, uniform grid t_j = j T / N. Scheme of Diethelm, Ford and Freed
    (Numer. Algorithms 29, 3-22, 2002). Cost O(N^2). Convergence order is
    min(2, 1 + alpha) for sufficiently smooth solutions; for solutions that
    are not smooth at t = 0 (typical when alpha < 1) the observed order can be
    lower.

    Returns (t, y), arrays of length N + 1.
    """
    m = math.ceil(alpha)
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    if y0.size != m:
        raise ValueError(f"y0 must have {m} entries for alpha = {alpha}")
    h = T / N
    t = h * np.arange(N + 1)
    y = np.zeros(N + 1)
    fv = np.zeros(N + 1)
    y[0] = y0[0]
    fv[0] = f(t[0], y[0])

    def init(tj):
        return sum(y0[k] * tj**k / math.factorial(k) for k in range(m))

    ga1 = math.gamma(alpha + 1)
    ga2 = math.gamma(alpha + 2)
    for n in range(N):
        j = np.arange(0, n + 1)
        # predictor weights b_{j,n+1}
        b = ((n + 1 - j) ** alpha - (n - j) ** alpha) * h**alpha / ga1
        yp = init(t[n + 1]) + np.dot(b, fv[: n + 1])
        # corrector weights a_{j,n+1}
        a = np.empty(n + 1)
        a[0] = n ** (alpha + 1) - (n - alpha) * (n + 1) ** alpha
        if n >= 1:
            jj = np.arange(1, n + 1)
            a[1:] = ((n - jj + 2) ** (alpha + 1) + (n - jj) ** (alpha + 1)
                     - 2 * (n - jj + 1) ** (alpha + 1))
        a *= h**alpha / ga2
        y[n + 1] = init(t[n + 1]) + h**alpha / ga2 * f(t[n + 1], yp) + np.dot(a, fv[: n + 1])
        fv[n + 1] = f(t[n + 1], y[n + 1])
    return t, y
