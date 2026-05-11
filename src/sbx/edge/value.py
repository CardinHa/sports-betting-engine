from __future__ import annotations

from dataclasses import dataclass

from sbx.core.errors import SbxError


# ─────────────────────────────────────────────────────────────────────────────
# Primitive math (kept stable for backward compat / unit tests)
# ─────────────────────────────────────────────────────────────────────────────

def edge_pct(prob: float, decimal_odds: float) -> float:
    """Edge against the *vigged* implied prob. Used by legacy callers and tests.

    Prefer ``edge_vs_fair`` for any new gating logic — vigged edge over-credits
    plus-money picks because it includes the bookmaker's margin as "value".
    """
    if decimal_odds <= 1.0:
        raise SbxError(f"decimal_odds must be > 1.0, got {decimal_odds}")
    return prob - 1.0 / decimal_odds


def edge_vs_fair(prob: float, fair_prob: float) -> float:
    """Edge against the de-vigged fair probability. The honest edge."""
    return prob - fair_prob


def expected_value(prob: float, decimal_odds: float, stake: float = 1.0) -> float:
    b = decimal_odds - 1.0
    return stake * (prob * b - (1.0 - prob))


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    if decimal_odds <= 1.0:
        raise SbxError(f"decimal_odds must be > 1.0, got {decimal_odds}")
    b = decimal_odds - 1.0
    f = (b * prob - (1.0 - prob)) / b
    return max(0.0, f)


# ─────────────────────────────────────────────────────────────────────────────
# Price bucketing — drives every disciplined threshold
# ─────────────────────────────────────────────────────────────────────────────

def _lerp(t: float, v0: float, v1: float) -> float:
    return v0 + (v1 - v0) * max(0.0, min(1.0, t))


def price_bucket(price_american: int) -> str:
    """Categorize a price into one of: longshot | dog | near | heavy_fav.

    Buckets reflect both estimation uncertainty (worse for extremes) and market
    efficiency priors (markets are tighter at the edges of the distribution).
    """
    if price_american >= 300:
        return "longshot"
    if price_american >= 175:
        return "dog"
    if price_american >= -150:
        return "near"
    return "heavy_fav"


# ─────────────────────────────────────────────────────────────────────────────
# Bayesian shrinkage toward the market prior
# ─────────────────────────────────────────────────────────────────────────────

def shrink_to_market(
    model_prob: float,
    fair_prob: float,
    price_american: int,
    *,
    w_longshot: float = 0.50,
    w_dog: float = 0.65,
    w_near: float = 0.80,
    w_heavy_fav: float = 0.75,
    smooth_window: int = 25,
) -> float:
    """Return a blended probability ``w*model + (1-w)*fair`` where ``w``
    depends on the price bucket. The blend bakes in a market-efficiency prior:
    longshots get heaviest shrinkage because that's where the market is hardest
    to beat and where a model's point estimates have the widest error bars.

    Weights are linearly interpolated in a ±smooth_window window around each
    bucket boundary to avoid hard discontinuities from $1 line moves.
    """
    p = price_american
    # dog → longshot boundary at +300 (±window blend)
    if abs(p - 300) < smooth_window:
        t = (p - (300 - smooth_window)) / (2 * smooth_window)
        w = _lerp(t, w_dog, w_longshot)
    # near → heavy_fav boundary at -150 (±window blend)
    elif abs(p + 150) < smooth_window:
        t = (p - (-150 - smooth_window)) / (2 * smooth_window)
        w = _lerp(t, w_near, w_heavy_fav)
    else:
        bucket = price_bucket(p)
        if bucket == "longshot":
            w = w_longshot
        elif bucket == "dog":
            w = w_dog
        elif bucket == "near":
            w = w_near
        else:
            w = w_heavy_fav
    w = max(0.0, min(1.0, w))
    return w * model_prob + (1.0 - w) * fair_prob


# ─────────────────────────────────────────────────────────────────────────────
# Price-tiered thresholds
# ─────────────────────────────────────────────────────────────────────────────

def required_edge_for_price(
    price_american: int,
    *,
    longshot: float = 0.08,
    dog: float = 0.05,
    near: float = 0.025,
    heavy_fav: float = 0.025,
    smooth_window: int = 25,
) -> float:
    """Minimum edge required, linearly interpolated near bucket boundaries.

    Hard jumps at +175 (near→dog) and +300 (dog→longshot) are blended over a
    ±smooth_window range to prevent $1 line moves from flipping gate decisions.
    """
    p = price_american
    if abs(p - 175) < smooth_window:
        t = (p - (175 - smooth_window)) / (2 * smooth_window)
        return _lerp(t, near, dog)
    if abs(p - 300) < smooth_window:
        t = (p - (300 - smooth_window)) / (2 * smooth_window)
        return _lerp(t, dog, longshot)
    bucket = price_bucket(p)
    return {"longshot": longshot, "dog": dog, "near": near, "heavy_fav": heavy_fav}[bucket]


def required_ev_for_price(
    price_american: int,
    *,
    longshot: float = 0.10,
    dog: float = 0.05,
    near: float = 0.0,
    heavy_fav: float = 0.0,
    smooth_window: int = 25,
) -> float:
    """Minimum EV required, linearly interpolated near bucket boundaries."""
    p = price_american
    if abs(p - 175) < smooth_window:
        t = (p - (175 - smooth_window)) / (2 * smooth_window)
        return _lerp(t, near, dog)
    if abs(p - 300) < smooth_window:
        t = (p - (300 - smooth_window)) / (2 * smooth_window)
        return _lerp(t, dog, longshot)
    bucket = price_bucket(p)
    return {"longshot": longshot, "dog": dog, "near": near, "heavy_fav": heavy_fav}[bucket]


def model_underestimates_favorite(
    prob: float,
    fair_prob: float,
    price_american: int,
    *,
    max_lag_ratio: float = 2.0,
) -> bool:
    """True when the model predicts much less than the market implies for a favorite.

    Catches cases where a feature/data bug causes the model to drastically
    underestimate a heavily-priced side. Only applied to negative prices
    (favorites); plus-money sides are handled by ``excessive_disagreement``.
    """
    if price_american >= 0 or fair_prob <= 0 or prob <= 0:
        return False
    return fair_prob / prob > max_lag_ratio


def excessive_disagreement(
    prob: float,
    fair_prob: float,
    price_american: int,
    *,
    max_ratio_longshot: float = 1.75,
    max_ratio_dog: float = 2.00,
) -> bool:
    """True when the (shrunk) model claims a probability so much larger than
    fair that we should treat it as model error, not market mispricing.

    Only applied to plus-money picks where market efficiency is strongest.
    Negative-priced sides go through; their ratios are bounded near 1.
    """
    if price_american < 175 or fair_prob <= 0 or prob <= 0:
        return False
    ratio = prob / fair_prob
    bucket = price_bucket(price_american)
    if bucket == "longshot":
        return ratio > max_ratio_longshot
    if bucket == "dog":
        return ratio > max_ratio_dog
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Gate decision
# ─────────────────────────────────────────────────────────────────────────────

def no_bet_reason(
    *,
    edge: float,
    ev: float,
    confidence: float,
    min_edge: float,
    min_ev: float,
    min_conf: float,
    price_american: int = 0,
    max_underdog_price: int = 225,
    big_dog_min_edge: float = 0.05,
) -> str | None:
    """Legacy gate reason — preserved for backward compat. Prefer the
    disciplined-mode call path in ``risk.policy.final_gate``.
    """
    if confidence < min_conf:
        return "low_confidence"
    if ev < min_ev:
        return "low_ev"
    if price_american > max_underdog_price and edge < big_dog_min_edge:
        return "big_dog_thin_edge"
    if edge < min_edge:
        return "thin_edge"
    return None


def disciplined_no_bet_reason(
    *,
    shrunk_prob: float,
    fair_prob: float,
    edge_fair: float,
    ev: float,
    confidence: float,
    price_american: int,
    min_conf: float,
    edge_longshot: float = 0.08,
    edge_dog: float = 0.05,
    edge_near: float = 0.025,
    edge_heavy_fav: float = 0.025,
    ev_longshot: float = 0.10,
    ev_dog: float = 0.05,
    ev_near: float = 0.0,
    ev_heavy_fav: float = 0.0,
    max_ratio_longshot: float = 1.35,
    max_ratio_dog: float = 1.60,
    max_underdog_price: int = 225,
    big_dog_min_edge: float = 0.05,
    news_has_negative_flags: bool = False,
    news_veto_dog: bool = True,
) -> str | None:
    """Skeptical-by-default gate. Returns a reason string when the bet should
    be rejected, or None when it passes. Order matters — cheaper checks first,
    market-prior sanity checks before edge checks so we surface the best
    explanation of why we passed.
    """
    # 1. Confidence floor
    if confidence < min_conf:
        return "low_confidence"

    # 2. Hard underdog price cap — same rule as legacy gate.
    if price_american > max_underdog_price and edge_fair < big_dog_min_edge:
        return "big_dog_thin_edge"

    # 3. The bet must actually beat the fair line — not just the vigged line.
    if shrunk_prob <= fair_prob:
        return "below_fair_after_shrinkage"

    # 4. News veto — negative news on the side we're betting is a red flag regardless
    #    of which direction the price is. An injured favorite is just as bad as an
    #    injured underdog.
    if news_veto_dog and news_has_negative_flags:
        return "negative_news_flagged"

    # 5. Market-disagreement cap. Above the cap, the model is hallucinating;
    #    do this BEFORE the edge check so the rejection reason is honest.
    if excessive_disagreement(
        shrunk_prob, fair_prob, price_american,
        max_ratio_longshot=max_ratio_longshot,
        max_ratio_dog=max_ratio_dog,
    ):
        return "extreme_market_disagreement"

    # 5b. Favorite sanity check — model predicts far less than market implies.
    #     Likely a feature/data bug; the market has strong signal on heavy favs.
    if model_underestimates_favorite(shrunk_prob, fair_prob, price_american):
        return "model_far_below_market_fav"

    # 6. Price-tiered edge floor (vs fair, post-shrinkage).
    req_edge = required_edge_for_price(
        price_american,
        longshot=edge_longshot, dog=edge_dog, near=edge_near, heavy_fav=edge_heavy_fav,
    )
    if edge_fair < req_edge:
        return "thin_edge_for_price"

    # 7. Price-tiered EV floor.
    req_ev = required_ev_for_price(
        price_american,
        longshot=ev_longshot, dog=ev_dog, near=ev_near, heavy_fav=ev_heavy_fav,
    )
    if ev < req_ev:
        return "low_ev_for_risk"

    return None


# ─────────────────────────────────────────────────────────────────────────────
# ValueResult — extended to carry shrinkage and the honest edge
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ValueResult:
    prob: float            # The probability we actually bet on (post-shrinkage if applied)
    decimal_odds: float
    edge: float            # When fair_prob is supplied: edge over fair. Else: vigged edge (legacy).
    ev: float              # EV at ``prob``
    kelly: float           # Kelly at ``prob``
    raw_prob: float = 0.0  # Original model probability (pre-shrinkage)
    fair_prob: float = 0.0 # De-vigged market probability (0 when not supplied)
    raw_edge: float = 0.0  # raw_prob - fair_prob (or vigged edge in legacy mode)

    @classmethod
    def compute(
        cls,
        prob: float,
        decimal: float,
        *,
        fair_prob: float | None = None,
        price_american: int | None = None,
        shrink: bool = False,
        w_longshot: float = 0.50,
        w_dog: float = 0.65,
        w_near: float = 0.80,
        w_heavy_fav: float = 0.75,
    ) -> "ValueResult":
        """Compose a value result.

        Legacy path: ``ValueResult.compute(prob, decimal)`` — vigged edge,
        no shrinkage. Used by tests and backward-compat callers.

        Disciplined path: pass ``fair_prob`` (and optionally ``shrink=True``
        with ``price_american``) to get the de-vigged edge over the
        shrunk-toward-market probability.
        """
        if fair_prob is None:
            return cls(
                prob=prob,
                decimal_odds=decimal,
                edge=edge_pct(prob, decimal),
                ev=expected_value(prob, decimal),
                kelly=kelly_fraction(prob, decimal),
                raw_prob=prob,
                fair_prob=0.0,
                raw_edge=edge_pct(prob, decimal),
            )

        if shrink and price_american is not None:
            betting_prob = shrink_to_market(
                prob, fair_prob, price_american,
                w_longshot=w_longshot, w_dog=w_dog, w_near=w_near, w_heavy_fav=w_heavy_fav,
            )
        else:
            betting_prob = prob

        return cls(
            prob=betting_prob,
            decimal_odds=decimal,
            edge=edge_vs_fair(betting_prob, fair_prob),
            ev=expected_value(betting_prob, decimal),
            kelly=kelly_fraction(betting_prob, decimal),
            raw_prob=prob,
            fair_prob=fair_prob,
            raw_edge=edge_vs_fair(prob, fair_prob),
        )
