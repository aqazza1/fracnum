"""Fractional derivatives on uniform grids."""

import math

import numpy as np


def gl_weights(alpha, n):
    """Grünwald-Letnikov coefficients w_k = (-1)^k C(alpha, k), k = 0..n-1."""
    w = np.empty(n)
    w[0] = 1.0
    for k in range(1, n):
        w[k] = w[k - 1] * (1.0 - (alpha + 1.0) / k)
    return w


def gl_derivative(f, alpha, h):
    """Grünwald-Letnikov derivative of order alpha > 0 at grid points t_j = j h.

    f is sampled on t = 0, h, 2h, ...; the result has the same length. For
    functions with f(0) = 0 and enough smoothness this equals the
    Riemann-Liouville derivative; first-order accurate in h.
    """
    f = np.asarray(f, dtype=float)
    n = f.size
    w = gl_weights(alpha, n)
    out = np.empty(n)
    for j in range(n):
        out[j] = np.dot(w[: j + 1], f[j::-1][: j + 1])
    return out / h**alpha


def caputo_l1(f, alpha, h):
    """Caputo derivative of order 0 < alpha < 1 by the L1 scheme.

    f is sampled at t_j = j h. The scheme is O(h^(2-alpha)) for sufficiently
    smooth f. Returns the derivative at t_1..t_{n-1} with the value 0 stored
    at t_0 (the Caputo derivative of a constant is zero).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("L1 scheme requires 0 < alpha < 1")
    f = np.asarray(f, dtype=float)
    n = f.size
    b = (np.arange(1, n + 1) ** (1 - alpha) - np.arange(0, n) ** (1 - alpha))
    df = np.diff(f)
    out = np.zeros(n)
    c = h ** (-alpha) / math.gamma(2 - alpha)
    for j in range(1, n):
        out[j] = c * np.dot(b[:j], df[:j][::-1])
    return out
