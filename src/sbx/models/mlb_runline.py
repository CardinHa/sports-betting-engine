from __future__ import annotations

from math import exp, lgamma

import numpy as np


def _poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0 or k < 0:
        return 0.0
    return exp(-lam + k * np.log(max(lam, 1e-9)) - lgamma(k + 1))


def derive_runline_prob(
    expected_total: float,
    home_win_prob: float,
    run_line: float = -1.5,
) -> float:
    lam_total = max(expected_total, 1.0)
    lam_home = lam_total * home_win_prob
    lam_away = lam_total * (1.0 - home_win_prob)
    max_runs = 20
    prob = 0.0
    for h in range(max_runs + 1):
        for a in range(max_runs + 1):
            diff = h - a
            if run_line < 0:
                if diff > abs(run_line):
                    prob += _poisson_pmf(h, lam_home) * _poisson_pmf(a, lam_away)
            else:
                if diff + run_line > 0:
                    prob += _poisson_pmf(h, lam_home) * _poisson_pmf(a, lam_away)
    return min(max(prob, 0.01), 0.99)
