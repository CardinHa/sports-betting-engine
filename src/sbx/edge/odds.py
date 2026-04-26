from __future__ import annotations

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
    total = p_a + p_b
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return p_a / total, p_b / total


def devig_multiway(probs: list[float]) -> list[float]:
    total = sum(probs)
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return [p / total for p in probs]
