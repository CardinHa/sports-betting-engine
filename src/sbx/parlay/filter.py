from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from sbx.parlay.builder import ParlayCandidate
from sbx.parlay.correlation import CorrelationTable


@dataclass(frozen=True)
class FilterConfig:
    min_joint_ev: float
    max_pairwise_corr: float
    min_joint_prob: float = 0.0
    max_model_market_gap: float = math.inf


def _max_pairwise_corr(candidate: ParlayCandidate, table: CorrelationTable) -> float:
    legs = candidate.legs
    max_rho = 0.0
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            rho = abs(table.rho(legs[i].market, legs[i].side, legs[j].market, legs[j].side))
            if rho > max_rho:
                max_rho = rho
    return max_rho


def apply_filters(
    candidates: Iterable[ParlayCandidate],
    *,
    cfg: FilterConfig,
    table: CorrelationTable,
) -> list[ParlayCandidate]:
    kept: list[ParlayCandidate] = []
    for c in candidates:
        if c.ev < cfg.min_joint_ev:
            continue
        if c.joint_prob < cfg.min_joint_prob:
            continue
        if c.joint_prob - c.market_joint_prob > cfg.max_model_market_gap:
            continue
        if _max_pairwise_corr(c, table) > cfg.max_pairwise_corr:
            continue
        kept.append(c)
    return kept
