"""Promotion gate for LightGBM model artifacts.

A model is promoted only if ALL three criteria pass:
  1. Brier score on held-out test ≤ max_brier  (default 0.240; random baseline
     for a balanced binary outcome is 0.25, so anything below that is signal)
  2. Reliability bins (count ≥ 20) satisfy |mean_obs - mean_pred| ≤ max_reliability_gap
  3. Predicted-prob std ≥ min_prob_std  (non-degenerate distribution)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PromotionResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class PromotionGate:
    def __init__(
        self,
        max_brier: float = 0.240,
        max_reliability_gap: float = 0.10,
        min_prob_std: float = 0.07,
        n_reliability_bins: int = 10,
        min_bin_count: int = 20,
    ) -> None:
        self.max_brier = max_brier
        self.max_reliability_gap = max_reliability_gap
        self.min_prob_std = min_prob_std
        self.n_reliability_bins = n_reliability_bins
        self.min_bin_count = min_bin_count

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> PromotionResult:
        failures: list[str] = []

        brier = float(np.mean((probs - y_true) ** 2))
        prob_std = float(np.std(probs))

        # Criterion 1: Brier score
        if brier > self.max_brier:
            failures.append(f"Brier score {brier:.4f} > threshold {self.max_brier}")

        # Criterion 2: Reliability (calibration) curve
        bins = np.linspace(0.0, 1.0, self.n_reliability_bins + 1)
        for lo, hi in zip(bins[:-1], bins[1:], strict=False):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() < self.min_bin_count:
                continue
            mean_pred = float(probs[mask].mean())
            mean_obs = float(y_true[mask].mean())
            gap = abs(mean_obs - mean_pred)
            if gap > self.max_reliability_gap:
                failures.append(
                    f"Reliability bin [{lo:.1f},{hi:.1f}]: "
                    f"|{mean_obs:.3f} - {mean_pred:.3f}| = {gap:.3f} > {self.max_reliability_gap}"
                )

        # Criterion 3: Non-degenerate distribution
        if prob_std < self.min_prob_std:
            failures.append(
                f"Degenerate predictions: prob_std={prob_std:.4f} < {self.min_prob_std}"
            )

        return PromotionResult(
            passed=len(failures) == 0,
            failures=failures,
            metrics={
                "brier_score": round(brier, 4),
                "prob_std": round(prob_std, 4),
            },
        )
