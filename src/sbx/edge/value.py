from __future__ import annotations

from dataclasses import dataclass

def edge_pct(prob: float, decimal_odds: float) -> float:
    b = decimal_odds - 1.0
    if b <= 0:
        return prob - 1.0
    return prob - (1.0 - prob) / b


def expected_value(prob: float, decimal_odds: float, stake: float = 1.0) -> float:
    b = decimal_odds - 1.0
    return stake * (prob * b - (1.0 - prob))


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * prob - (1.0 - prob)) / b
    return max(0.0, f)


def no_bet_reason(
    *,
    edge: float,
    ev: float,
    confidence: float,
    min_edge: float,
    min_ev: float,
    min_conf: float,
) -> str | None:
    if edge < min_edge:
        return "thin_edge"
    if ev < min_ev:
        return "low_ev"
    if confidence < min_conf:
        return "low_confidence"
    return None


@dataclass(frozen=True)
class ValueResult:
    prob: float
    decimal_odds: float
    edge: float
    ev: float
    kelly: float

    @classmethod
    def compute(cls, prob: float, decimal: float) -> "ValueResult":
        return cls(
            prob=prob,
            decimal_odds=decimal,
            edge=edge_pct(prob, decimal),
            ev=expected_value(prob, decimal),
            kelly=kelly_fraction(prob, decimal),
        )
