"""Special functions."""

import math

import numpy as np


def mittag_leffler(alpha, beta, z, tol=1e-16, max_terms=500):
    """Two-parameter Mittag-Leffler function E_{alpha,beta}(z) by its power series.

    E_{a,b}(z) = sum_{k>=0} z^k / Gamma(a k + b),  a > 0.

    The direct series loses accuracy through cancellation when |z| is large and
    z is negative; a ValueError is raised for |z| > 15 rather than returning
    unreliable values. Real z only. Use mpmath or dedicated algorithms
    (e.g. Garrappa 2015) outside this range.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    z = np.asarray(z, dtype=float)
    if np.any(np.abs(z) > 15.0):
        raise ValueError("|z| > 15: the power series is not reliable here")
    out = np.zeros_like(z)
    for k in range(max_terms):
        arg = alpha * k + beta
        if arg > 170:  # Gamma overflow; terms are negligible for |z| <= 15
            break
        term = z**k / math.gamma(arg)
        out = out + term
        if k > 5 and np.max(np.abs(term)) < tol * max(1.0, np.max(np.abs(out))):
            break
    return out
