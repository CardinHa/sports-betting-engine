from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sbx.edge.odds import american_to_decimal


@dataclass(frozen=True)
class HitRateRow:
    group: str
    total: int
    hits: int
    rate: float


@dataclass(frozen=True)
class RoiResult:
    total_staked: float
    total_returned: float
    roi_pct: float


@dataclass(frozen=True)
class CalibrationBin:
    bin_lower: float
    bin_upper: float
    mean_predicted: float
    mean_observed: float
    count: int


def brier_score(recs: list[dict]) -> float:
    # Only decisive outcomes (hit/miss) are scoreable — a push or void isn't a
    # wrong prediction, so counting it as an implicit "miss" (outcome=0.0)
    # would bias the score against otherwise-correct picks that happened to
    # push.
    scoreable = [r for r in recs if r.get("result") in ("hit", "miss")]
    if not scoreable:
        return 0.0
    total = 0.0
    for r in scoreable:
        outcome = 1.0 if r["result"] == "hit" else 0.0
        total += (r["model_prob"] - outcome) ** 2
    return total / len(scoreable)


def hit_rate_breakdown(recs: list[dict], group_by: str) -> list[HitRateRow]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if r.get("status") not in ("settled",):
            continue
        # Pushes/voids are neither a hit nor a miss — excluding them keeps
        # the denominator to decisive bets only, instead of silently
        # counting them as losses.
        if r.get("result") not in ("hit", "miss"):
            continue
        if group_by == "market":
            key = r["market"]
        elif group_by == "tier":
            key = r["tier"]
        elif group_by == "market_tier":
            key = f"{r['market']}/{r['tier']}"
        elif group_by == "model_version":
            key = r.get("model_version", "unknown")
        elif group_by == "weight_class":
            key = r.get("weight_class") or "unknown"
        else:
            key = "all"
        groups[key].append(r)

    rows = []
    for name, group_recs in sorted(groups.items()):
        hits = sum(1 for r in group_recs if r["result"] == "hit")
        total = len(group_recs)
        rows.append(HitRateRow(group=name, total=total, hits=hits, rate=hits / total if total else 0.0))
    return rows


def _hit_return(stake: float, price_american: int | None) -> float:
    """Total returned to bettor on a hit = stake * decimal odds. Falls back to
    2x stake (~+100 odds) if price is missing — only happens for legacy rows."""
    if price_american is None or price_american == 0:
        return stake * 2.0
    return stake * american_to_decimal(int(price_american))


def roi_flat(recs: list[dict]) -> RoiResult:
    """Each settled rec stakes 1 unit. Returned = decimal-odds payout on hit,
    stake back on push/void, 0 on miss."""
    settled = [r for r in recs if r.get("status") == "settled"]
    staked = float(len(settled))
    returned = 0.0
    for r in settled:
        if r["result"] == "hit":
            returned += _hit_return(1.0, r.get("price_american"))
        elif r["result"] in ("push", "void"):
            returned += 1.0
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=staked, total_returned=round(returned, 4), roi_pct=round(pct, 2))


def roi_tiered(recs: list[dict]) -> RoiResult:
    """Honors suggested_units. Hit pays stake * decimal odds; push/void returns stake."""
    settled = [r for r in recs if r.get("status") == "settled"]
    staked = sum(r["suggested_units"] for r in settled)
    returned = 0.0
    for r in settled:
        u = r["suggested_units"]
        if r["result"] == "hit":
            returned += _hit_return(u, r.get("price_american"))
        elif r["result"] in ("push", "void"):
            returned += u
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=round(staked, 4), total_returned=round(returned, 4), roi_pct=round(pct, 2))


def reliability_curve(recs: list[dict], n_bins: int = 10) -> list[CalibrationBin]:
    bins: list[CalibrationBin] = []
    width = 1.0 / n_bins
    for i in range(n_bins):
        lo = i * width
        hi = (i + 1) * width
        in_bin = [r for r in recs if lo <= r["model_prob"] < hi or (i == n_bins - 1 and r["model_prob"] == hi)]
        if not in_bin:
            bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi, mean_predicted=0.0, mean_observed=0.0, count=0))
            continue
        mean_pred = sum(r["model_prob"] for r in in_bin) / len(in_bin)
        mean_obs = sum(1.0 if r["result"] == "hit" else 0.0 for r in in_bin) / len(in_bin)
        bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi, mean_predicted=round(mean_pred, 4),
                                    mean_observed=round(mean_obs, 4), count=len(in_bin)))
    return bins
