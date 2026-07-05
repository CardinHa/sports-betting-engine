from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings
from sbx.edge.odds import american_to_implied

_WEIGHTS = {
    "calibration": 0.20,
    "model_agreement": 0.15,
    "uncertainty": 0.15,
    "completeness": 0.15,
    "freshness": 0.10,
    "historical_hit_rate": 0.15,
    "market_reliability": 0.10,
}


@dataclass(frozen=True)
class ConfidenceInput:
    calibration_score: float
    model_agreement: float
    uncertainty_width: float
    data_completeness: float
    data_freshness: float
    historical_hit_rate: float
    market_reliability: float


def compute_confidence(inp: ConfidenceInput) -> float:
    uncertainty_score = max(0.0, 1.0 - inp.uncertainty_width / 0.40)
    raw = (
        _WEIGHTS["calibration"] * inp.calibration_score
        + _WEIGHTS["model_agreement"] * inp.model_agreement
        + _WEIGHTS["uncertainty"] * uncertainty_score
        + _WEIGHTS["completeness"] * inp.data_completeness
        + _WEIGHTS["freshness"] * inp.data_freshness
        + _WEIGHTS["historical_hit_rate"] * inp.historical_hit_rate
        + _WEIGHTS["market_reliability"] * inp.market_reliability
    )
    return round(min(max(raw * 100, 0), 100), 1)


def price_uncertainty_width(price_american: int) -> float:
    """Map an American odds price to a market-uncertainty width in [0, 0.40].

    NOTE: This function was reconstructed from its call-site contracts in
    ``sbx.pipelines.recommend_mlb`` and ``sbx.pipelines.recommend_ufc`` (the
    original implementation was lost). Both callers do::

        _price_uw = price_uncertainty_width(quote.price_american)
        _market_reliability = min(0.90, 0.60 + (0.30 - _price_uw) * 1.5)

    which implies: the result must be bounded to [0, 0.40], and market
    reliability should fall as the width grows — i.e. width should be
    *widest* for longshots (heavily-underdog prices, sparser/thinner
    markets, less reliable devigged probabilities) and *narrowest* for
    near-even or heavily-favored prices (deep, liquid, well-priced markets).
    ``uncertainty_width`` on ``ConfidenceInput`` is fed the same value and is
    likewise scaled against a 0.40 ceiling (see ``compute_confidence``).

    We derive the width from the price's implied probability: width grows
    linearly as implied probability falls, from ~0 for a near-certain
    favorite up to 0.40 for a near-impossible longshot.
    """
    implied = american_to_implied(price_american)
    return round(max(0.0, min(0.40, 0.40 * (1.0 - implied))), 4)


def tier_label(confidence: float) -> str:
    s = get_settings()
    if confidence >= s.tier_very_high:
        return "Very High"
    if confidence >= s.tier_high:
        return "High"
    if confidence >= s.tier_moderate:
        return "Moderate"
    if confidence >= s.tier_low:
        return "Low"
    return "Pass"
