from __future__ import annotations


def ewma(data: list[float], span: int) -> list[float]:
    if not data:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [data[0]]
    for v in data[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def rolling_rate(binary: list[int], window: int) -> list[float]:
    out: list[float] = []
    for i in range(len(binary)):
        start = max(0, i - window + 1)
        w = i - start + 1
        total = sum(binary[start : i + 1])
        out.append(total / w)
    return out
