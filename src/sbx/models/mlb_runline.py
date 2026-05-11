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
    # Pythagorean exponent ≈ 1.83 for MLB; derive run share from win prob
    # p_win ≈ lam_home^x / (lam_home^x + lam_away^x), solve for run ratio
    # Simplified: use lam_home/lam_away ratio consistent with win_prob via Pythagorean
    pyth_exp = 1.83
    # ratio r = lam_home/lam_away satisfies: r^pyth_exp / (r^pyth_exp + 1) = home_win_prob
    # Solve: r^pyth_exp = home_win_prob / (1 - home_win_prob)
    win_ratio = max(home_win_prob, 0.001) / max(1 - home_win_prob, 0.001)
    run_ratio = win_ratio ** (1.0 / pyth_exp)
    lam_home = lam_total * run_ratio / (1.0 + run_ratio)
    lam_away = lam_total - lam_home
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
