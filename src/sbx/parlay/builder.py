from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Iterable

from sbx.core.config import get_settings
from sbx.edge.odds import american_to_decimal
from sbx.parlay.correlation import CorrelationTable, adjust_joint_probability


class ParlayTemplate(str, Enum):
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"


@dataclass(frozen=True)
class LegCandidate:
    recommendation_id: int
    game_id: int
    market: str
    side: str
    line: float | None
    model_prob: float
    price_american: int
    tier: str
    confidence: float
    fair_prob: float = 0.0  # de-vigged market probability; 0 = unknown (falls back to vigged)


@dataclass
class ParlayCandidate:
    template: str
    num_legs: int
    joint_prob: float
    market_joint_prob: float
    corr_adjustment: float
    payout_decimal: float
    ev: float
    confidence: float
    legs: list[LegCandidate] = field(default_factory=list)


TEMPLATE_SPECS = {
    ParlayTemplate.CONSERVATIVE: {"num_legs": (2, 2), "allowed_tiers": {"High", "Very High"}, "max_payout": 6.0},
    ParlayTemplate.BALANCED:     {"num_legs": (2, 3), "allowed_tiers": {"Moderate", "High", "Very High"}, "max_payout": 10.0},
    ParlayTemplate.AGGRESSIVE:   {"num_legs": (3, 4), "allowed_tiers": {"Moderate", "High", "Very High"}, "max_payout": 25.0},
}


def _eligible_legs(legs: Iterable[LegCandidate], allowed_tiers: set[str]) -> list[LegCandidate]:
    return [l for l in legs if l.tier in allowed_tiers]


def _unique_games(combo: tuple[LegCandidate, ...]) -> bool:
    return len({l.game_id for l in combo}) == len(combo)


def _assemble(combo: tuple[LegCandidate, ...], template: ParlayTemplate, table: CorrelationTable) -> ParlayCandidate:
    legs = list(combo)
    s_cfg = get_settings()
    d = s_cfg.parlay_leg_prob_discount
    # Shrink each leg's prob toward 0.5 by (1-d) before joint calculation.
    # Individual model probs can be miscalibrated at the few-percent level;
    # that error compounds multiplicatively across legs, so we apply a small
    # conservative discount to the joint-prob estimate only.
    raw_probs = [l.model_prob for l in legs]
    probs = [d * p + (1.0 - d) * 0.5 for p in raw_probs]
    leg_pairs = [(l.market, l.side) for l in legs]
    # Use de-vigged fair_prob for an honest market baseline. Fall back to vigged
    # implied (1/decimal) only when fair_prob was not populated (legacy rows).
    market_probs_indep = 1.0
    for l in legs:
        if l.fair_prob > 0.0:
            market_probs_indep *= l.fair_prob
        else:
            dec = american_to_decimal(l.price_american)
            market_probs_indep *= 1.0 / dec
    joint = adjust_joint_probability(probs, leg_pairs, table)
    independence = 1.0
    for p in probs:
        independence *= p
    payout = 1.0
    for l in legs:
        payout *= american_to_decimal(l.price_american)
    ev = joint * (payout - 1.0) - (1.0 - joint)
    confidence = sum(l.confidence for l in legs) / len(legs)
    return ParlayCandidate(
        template=template.value,
        num_legs=len(legs),
        joint_prob=joint,
        market_joint_prob=market_probs_indep,
        corr_adjustment=joint - independence,
        payout_decimal=payout,
        ev=ev,
        confidence=confidence,
        legs=legs,
    )


def build_parlays(
    legs: Iterable[LegCandidate],
    *,
    templates: Iterable[ParlayTemplate],
    table: CorrelationTable,
) -> list[ParlayCandidate]:
    """Build parlay candidates across templates, deduplicated by leg-set.

    Templates often share leg eligibility (High/Very-High legs satisfy both
    conservative and balanced), which would otherwise generate identical
    parlays under different template labels. We process templates in the
    given order and keep the first occurrence of each unique leg-set, so the
    "tightest" template wins (conservative before balanced before aggressive
    when the call site passes them in that order).
    """
    legs = list(legs)
    out: list[ParlayCandidate] = []
    seen: set[frozenset[int]] = set()
    for tpl in templates:
        spec = TEMPLATE_SPECS[tpl]
        pool = _eligible_legs(legs, spec["allowed_tiers"])
        lo, hi = spec["num_legs"]
        for n in range(lo, hi + 1):
            for combo in combinations(pool, n):
                if not _unique_games(combo):
                    continue
                key = frozenset(l.recommendation_id for l in combo)
                if key in seen:
                    continue
                candidate = _assemble(combo, tpl, table)
                if candidate.payout_decimal > spec["max_payout"]:
                    continue
                seen.add(key)
                out.append(candidate)
    return out
