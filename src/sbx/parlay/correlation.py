from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml


def leg_key(market: str, side: str) -> str:
    return f"{market}_{side}"


@dataclass(frozen=True)
class CorrelationTable:
    pairs: dict[tuple[str, str], float]

    @classmethod
    def load(cls, path: Path) -> CorrelationTable:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        pairs: dict[tuple[str, str], float] = {}
        for entry in data.get("pairs", []):
            a, b = entry["a"], entry["b"]
            rho = float(entry["rho"])
            key = tuple(sorted([a, b]))
            pairs[key] = rho
        return cls(pairs=pairs)

    @classmethod
    def load_default(cls) -> CorrelationTable:
        return cls.load(Path("data/static/mlb_correlation.yaml"))

    def rho(self, m1: str, s1: str, m2: str, s2: str) -> float:
        k1, k2 = leg_key(m1, s1), leg_key(m2, s2)
        key = tuple(sorted([k1, k2]))
        return self.pairs.get(key, 0.0)


def adjust_joint_probability(
    probs: Sequence[float],
    legs: Sequence[tuple[str, str]],
    table: CorrelationTable,
) -> float:
    """Adjust independence joint probability using pairwise correlations.

    For two correlated binary outcomes:
        P(A∩B) = P(A)*P(B) + rho * sqrt(P(A)*(1-P(A))*P(B)*(1-P(B)))

    For N>2 legs we compose pairwise: start from independence product, then add
    the pairwise covariance terms. Result is clipped to [0, min(probs)] so it
    never exceeds the tightest marginal.
    """
    if not probs:
        return 0.0
    base = 1.0
    for p in probs:
        base *= p
    bonus = 0.0
    for i in range(len(probs)):
        for j in range(i + 1, len(probs)):
            pi, pj = probs[i], probs[j]
            rho = table.rho(legs[i][0], legs[i][1], legs[j][0], legs[j][1])
            if rho == 0.0:
                continue
            bonus += rho * ((pi * (1 - pi) * pj * (1 - pj)) ** 0.5)
    joint = base + bonus
    return max(0.0, min(joint, min(probs)))
