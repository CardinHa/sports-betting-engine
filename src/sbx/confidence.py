from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings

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
