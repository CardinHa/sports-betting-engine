from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sbx.parlay.builder import ParlayCandidate
from sbx.parlay.correlation import CorrelationTable


@dataclass(frozen=True)
class FilterConfig:
    min_joint_ev: float
    max_pairwise_corr: float
    min_joint_prob: float = 0.0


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
        if _max_pairwise_corr(c, table) > cfg.max_pairwise_corr:
            continue
        kept.append(c)
    return kept
