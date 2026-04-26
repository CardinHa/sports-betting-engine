from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings
from sbx.edge.value import no_bet_reason


def compute_risk_score(*, edge: float, confidence: float, tier: str) -> float:
    edge_component = max(0.0, 1.0 - edge / 0.10)
    conf_component = max(0.0, 1.0 - confidence / 100.0)
    tier_penalty = {"Very High": 0.0, "High": 0.1, "Moderate": 0.25, "Low": 0.45, "Pass": 1.0}
    t = tier_penalty.get(tier, 0.5)
    score = 0.35 * edge_component + 0.35 * conf_component + 0.30 * t
    return round(min(max(score, 0.0), 1.0), 4)


@dataclass(frozen=True)
class GateResult:
    approved: bool
    reason: str | None


def final_gate(
    *,
    edge: float,
    ev: float,
    confidence: float,
    tier: str,
    suggested_units: float,
    risk_score: float,
) -> GateResult:
    s = get_settings()
    reason = no_bet_reason(
        edge=edge, ev=ev, confidence=confidence,
        min_edge=s.min_edge, min_ev=s.min_ev, min_conf=s.min_confidence,
    )
    if reason:
        return GateResult(approved=False, reason=reason)
    if tier == "Pass":
        return GateResult(approved=False, reason="pass_tier")
    if suggested_units <= 0:
        return GateResult(approved=False, reason="zero_units")
    return GateResult(approved=True, reason=None)
