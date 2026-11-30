# fracnum

Small, tested, NumPy-only tools for fractional calculus and Caputo fractional differential equations.

| Function | What it does |
|---|---|
| `mittag_leffler(alpha, beta, z)` | Two-parameter Mittag-Leffler function by its power series (real `z`, `|z| ≤ 15`; raises outside this range instead of returning unreliable values) |
| `gl_derivative(f, alpha, h)` | Grünwald–Letnikov derivative on a uniform grid, O(h) |
| `caputo_l1(f, alpha, h)` | Caputo derivative, 0 < α < 1, L1 scheme, O(h^(2−α)) |
| `solve_caputo_abm(f, alpha, y0, T, N)` | Adams–Bashforth–Moulton predictor–corrector for `D^α y = f(t, y)` (Diethelm–Ford–Freed 2002) |

## Install and run

```
git clone https://github.com/aqazza1/fracnum
cd fracnum
python -m pip install -e .
python examples/relaxation.py
```

```python
import numpy as np
from fracnum import mittag_leffler, solve_caputo_abm

# D^0.8 y = -y, y(0) = 1  ->  y(t) = E_{0.8}(-t^0.8)
t, y = solve_caputo_abm(lambda t, y: -y, 0.8, [1.0], 5.0, 500)
print(np.max(np.abs(y - mittag_leffler(0.8, 1, -t**0.8))))
```

Output of `examples/relaxation.py` (max error against the exact solution on [0, 5], N = 500):

```
alpha=0.5: 8.07e-04
alpha=0.8: 3.20e-05
alpha=1.0: 6.18e-06
```

## Verification

`python -m unittest discover -s tests` checks, among others: `E_{1,1}(z) = exp(z)`, `E_{2,1}(−z²) = cos z`, `E_{1/2,1}(z) = exp(z²) erfc(−z)`; GL and Caputo derivatives of t² against the closed form (with observed L1 order ≥ 2−α); ABM against `E_α(−t^α)` for α ∈ {0.5, 0.8, 1, 1.5}; and convergence on a manufactured smooth solution.

## Scope and limits

- Scalar equations, uniform grids, O(N²) cost (full memory term). Not a replacement for production-grade solvers; it is meant to be readable, checkable and easy to extend.
- For solutions that are not smooth at t = 0, which is typical when α < 1, observed convergence is below the nominal order.
- The Mittag-Leffler series is not reliable for large negative arguments; see Garrappa (2015) for robust algorithms.

## References

- K. Diethelm, N. J. Ford, A. D. Freed, "Detailed error analysis for a fractional Adams method", *Numer. Algorithms* 29 (2002) 3–22.
- I. Podlubny, *Fractional Differential Equations*, Academic Press, 1999.

## Licence

MIT. See `CITATION.cff` to cite.
