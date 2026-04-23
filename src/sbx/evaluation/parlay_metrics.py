from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class ParlayHitRateRow:
    num_legs: int
    total: int
    hits: int
    rate: float


@dataclass(frozen=True)
class ParlayPayoutRow:
    template: str
    total: int
    expected_payout_avg: float
    realized_payout_avg: float
    edge_realized: float


@dataclass(frozen=True)
class ParlayProbRow:
    template: str
    num_legs: int
    avg_model_prob: float
    avg_market_prob: float
    prob_gap: float


@dataclass(frozen=True)
class CorrFlag:
    parlay_id: int
    corr_adjustment: float
    result: str
    note: str


def parlay_hit_rate_by_legs(parlays: list[dict]) -> list[ParlayHitRateRow]:
    if not parlays:
        return []
    groups: dict[int, list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[p["num_legs"]].append(p)
    rows = []
    for legs, group in sorted(groups.items()):
        hits = sum(1 for p in group if p["result"] == "hit")
        rows.append(ParlayHitRateRow(num_legs=legs, total=len(group), hits=hits,
                                      rate=hits / len(group) if group else 0.0))
    return rows


def parlay_payout_analysis(parlays: list[dict]) -> list[ParlayPayoutRow]:
    if not parlays:
        return []
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[p["template"]].append(p)
    rows = []
    for tpl, group in sorted(groups.items()):
        exp_avg = sum(p["payout_decimal"] * p["suggested_stake"] for p in group) / len(group)
        real_avg = sum(p["realized_payout"] for p in group) / len(group)
        edge = ((real_avg - exp_avg) / exp_avg * 100) if exp_avg > 0 else 0.0
        rows.append(ParlayPayoutRow(template=tpl, total=len(group),
                                     expected_payout_avg=round(exp_avg, 2),
                                     realized_payout_avg=round(real_avg, 2),
                                     edge_realized=round(edge, 2)))
    return rows


def parlay_prob_analysis(parlays: list[dict]) -> list[ParlayProbRow]:
    if not parlays:
        return []
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[(p["template"], p["num_legs"])].append(p)
    rows = []
    for (tpl, legs), group in sorted(groups.items()):
        avg_model = sum(p["joint_prob"] for p in group) / len(group)
        avg_market = sum(p.get("market_joint_prob", 0.0) or 0.0 for p in group) / len(group)
        rounded_model = round(avg_model, 4)
        rounded_market = round(avg_market, 4)
        rows.append(ParlayProbRow(template=tpl, num_legs=legs,
                                   avg_model_prob=rounded_model,
                                   avg_market_prob=rounded_market,
                                   prob_gap=rounded_model - rounded_market))
    return rows


from sbx.evaluation.metrics import CalibrationBin


def parlay_reliability_curve(parlays: list[dict], n_bins: int = 10) -> list[CalibrationBin]:
    """Bin settled parlays by joint_prob and report hit frequency per bin.

    Mirrors reliability_curve for straight bets but uses joint_prob (the
    correlation-adjusted parlay probability). Only settled parlays count;
    hit = 1, everything else (miss/push/void) = 0.
    """
    settled = [p for p in parlays if p.get("status") == "settled" and p.get("result") is not None]
    bins: list[CalibrationBin] = []
    width = 1.0 / n_bins
    for i in range(n_bins):
        lo = i * width
        hi = (i + 1) * width
        in_bin = [
            p for p in settled
            if lo <= p["joint_prob"] < hi
            or (i == n_bins - 1 and p["joint_prob"] == hi)
        ]
        if not in_bin:
            bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi,
                                        mean_predicted=0.0, mean_observed=0.0, count=0))
            continue
        mean_pred = sum(p["joint_prob"] for p in in_bin) / len(in_bin)
        mean_obs = sum(1.0 if p["result"] == "hit" else 0.0 for p in in_bin) / len(in_bin)
        bins.append(CalibrationBin(
            bin_lower=lo, bin_upper=hi,
            mean_predicted=round(mean_pred, 4),
            mean_observed=round(mean_obs, 4),
            count=len(in_bin),
        ))
    return bins


def parlay_correlation_flags(parlays: list[dict], threshold: float = 0.15) -> list[CorrFlag]:
    if not parlays:
        return []
    flags = []
    for i, p in enumerate(parlays):
        if p.get("status") != "settled":
            continue
        if p["corr_adjustment"] > threshold:
            pid = p.get("id", i)
            note = (f"high correlation adjustment ({p['corr_adjustment']:.2f}) and "
                    f"{'missed' if p['result'] == 'miss' else 'hit'} — "
                    f"{'independence assumption may be wrong' if p['result'] == 'miss' else 'correlation worked in favor'}")
            flags.append(CorrFlag(parlay_id=pid, corr_adjustment=p["corr_adjustment"],
                                   result=p["result"], note=note))
    return flags
