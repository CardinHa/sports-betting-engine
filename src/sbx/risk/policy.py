from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings
from sbx.edge.value import disciplined_no_bet_reason, no_bet_reason


def compute_risk_score(*, edge: float, confidence: float, tier: str, edge_ref: float = 0.10) -> float:
    """Risk score in [0, 1]; lower is better.

    ``edge_ref`` is the saturation point where edge contributes zero risk.
    Pass ``edge_ref=0.06`` for disciplined-mode callers where edge is vs-fair
    (typical range 0.02-0.06) vs the legacy 0.10 reference for vigged edge.
    """
    edge_component = max(0.0, 1.0 - edge / max(edge_ref, 1e-9))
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
    price_american: int = 0,
    # Disciplined-mode params. Pass these to enable price-tiered checks,
    # market-prior sanity, and news veto. When omitted, falls back to the
    # legacy gate (kept for backward compat with tests).
    shrunk_prob: float | None = None,
    fair_prob: float | None = None,
    news_has_negative_flags: bool = False,
) -> GateResult:
    s = get_settings()

    use_disciplined = (
        s.disciplined_gate
        and shrunk_prob is not None
        and fair_prob is not None
    )

    if use_disciplined:
        # Always derive edge_fair from the shrunk/fair probs — never trust the caller's
        # edge param, which may be on a different scale (vigged vs fair) depending on path.
        _edge_fair = shrunk_prob - fair_prob
        reason = disciplined_no_bet_reason(
            shrunk_prob=shrunk_prob,
            fair_prob=fair_prob,
            edge_fair=_edge_fair,
            ev=ev,
            confidence=confidence,
            price_american=price_american,
            min_conf=s.min_confidence,
            edge_longshot=s.min_edge_longshot,
            edge_dog=s.min_edge_dog,
            edge_near=s.min_edge_near,
            edge_heavy_fav=s.min_edge_heavy_fav,
            ev_longshot=s.min_ev_longshot,
            ev_dog=s.min_ev_dog,
            ev_near=s.min_ev_near,
            ev_heavy_fav=s.min_ev_heavy_fav,
            max_ratio_longshot=s.max_prob_ratio_longshot,
            max_ratio_dog=s.max_prob_ratio_dog,
            max_underdog_price=s.max_underdog_price,
            big_dog_min_edge=s.big_dog_min_edge,
            news_has_negative_flags=news_has_negative_flags,
            news_veto_dog=s.news_veto_dog,
        )
    else:
        reason = no_bet_reason(
            edge=edge, ev=ev, confidence=confidence,
            min_edge=s.min_edge, min_ev=s.min_ev, min_conf=s.min_confidence,
            price_american=price_american,
            max_underdog_price=s.max_underdog_price,
            big_dog_min_edge=s.big_dog_min_edge,
        )

    if reason:
        return GateResult(approved=False, reason=reason)
    if shrunk_prob is not None and 0.60 <= shrunk_prob < 0.70:
        return GateResult(approved=False, reason="overconfident_band")
    if tier == "Pass":
        return GateResult(approved=False, reason="pass_tier")
    if suggested_units <= 0:
        return GateResult(approved=False, reason="zero_units")
    return GateResult(approved=True, reason=None)
