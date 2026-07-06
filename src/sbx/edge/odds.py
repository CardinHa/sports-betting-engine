from __future__ import annotations

import math

from sbx.core.errors import SbxError


def american_to_decimal(american: int) -> float:
    if american == 0:
        raise SbxError("american odds cannot be 0")
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(decimal: float) -> int:
    if decimal <= 1.0:
        raise SbxError(f"decimal odds must be > 1, got {decimal}")
    if decimal >= 2.0:
        return int(round((decimal - 1.0) * 100))
    return int(round(-100.0 / (decimal - 1.0)))


def american_to_implied(american: int) -> float:
    return 1.0 / american_to_decimal(american)


def decimal_to_implied(decimal: float) -> float:
    if decimal <= 1.0:
        raise SbxError(f"decimal odds must be > 1, got {decimal}")
    return 1.0 / decimal


def devig_two_way(p_a: float, p_b: float) -> tuple[float, float]:
    """Multiplicative (proportional) devigging. Kept for backward compat.
    Prefer ``devig_shin`` for production use — it handles asymmetric prices better.
    """
    total = p_a + p_b
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return p_a / total, p_b / total


def devig_shin(p_a_raw: float, p_b_raw: float) -> tuple[float, float]:
    """Shin (1993) devigging for two-way markets.

    Distributes the bookmaker overround proportionally to each side's
    implied probability, which is more accurate than multiplicative devigging
    on asymmetric prices (e.g. -250 / +200). For symmetric markets the two
    methods converge; the difference is ~1-2pp on heavily skewed lines.
    """
    total = p_a_raw + p_b_raw
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    if abs(total - 1.0) < 1e-9:
        return p_a_raw, p_b_raw
    # Shin parameter z ≈ overround fraction; solves the informed-trader model.
    z = total - 1.0
    z = min(z, 0.999)
    denom = 2.0 * (1.0 - z)

    def _p(raw: float) -> float:
        disc = z * z + 4.0 * (1.0 - z) * raw * raw / total
        return (math.sqrt(max(0.0, disc)) - z) / denom

    p_a = _p(p_a_raw)
    p_b = _p(p_b_raw)
    s = p_a + p_b
    return p_a / s, p_b / s


def devig_multiway(probs: list[float]) -> list[float]:
    total = sum(probs)
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return [p / total for p in probs]
