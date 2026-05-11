"""Bankroll P&L tracker.

Computes running profit/loss from all graded (settled) Recommendations
across both MLB and UFC. Uses realized_units when available, otherwise
reconstructs from result + price_american.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Sequence

from sqlalchemy import select

from sbx.core.config import get_settings
from sbx.data.db import session_scope
from sbx.data.schema import Recommendation


@dataclass
class BankrollSnapshot:
    starting: float
    unit_size: float

    total_bets: int
    wins: int
    losses: int
    pushes: int

    units_staked: float
    units_pnl: float
    roi_pct: float

    cash_staked: float
    cash_pnl: float
    current_bankroll: float

    current_win_streak: int
    current_loss_streak: int
    max_win_streak: int
    max_loss_streak: int

    by_sport: dict[str, "SportBreakdown"]


@dataclass
class SportBreakdown:
    sport: str
    bets: int
    wins: int
    losses: int
    units_staked: float
    units_pnl: float
    roi_pct: float


def _payout_multiplier(price: int) -> float:
    if price < 0:
        return 100.0 / abs(price)
    return price / 100.0


def _net_units_for(rec: Recommendation) -> float:
    """Net P&L in units for a settled rec (positive = profit, negative = loss)."""
    if rec.realized_units is not None:
        return rec.realized_units
    # Reconstruct from result + price (fallback for legacy rows)
    result = (rec.result or "").lower()
    if result == "hit":
        return rec.suggested_units * _payout_multiplier(rec.price_american)
    if result == "miss":
        return -rec.suggested_units
    # push / void: no P&L
    return 0.0


def compute_bankroll(
    sport: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> BankrollSnapshot:
    """Compute bankroll snapshot from all settled recommendations."""
    cfg = get_settings()

    with session_scope() as s:
        stmt = select(Recommendation).where(
            Recommendation.status == "settled",
            Recommendation.result.isnot(None),
        )
        if sport:
            stmt = stmt.where(Recommendation.sport == sport.upper())
        if date_from:
            dt_from = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
            stmt = stmt.where(Recommendation.created_at_utc >= dt_from)
        if date_to:
            dt_to = datetime(date_to.year, date_to.month, date_to.day, 23, 59, 59, tzinfo=timezone.utc)
            stmt = stmt.where(Recommendation.created_at_utc <= dt_to)
        stmt = stmt.order_by(Recommendation.created_at_utc)
        recs: Sequence[Recommendation] = s.scalars(stmt).all()

    total_bets = 0
    wins = 0
    losses = 0
    pushes = 0
    units_staked = 0.0
    units_pnl = 0.0

    max_win = 0
    max_loss = 0
    cur_win = 0
    cur_loss = 0

    sport_data: dict[str, list] = {}

    for rec in recs:
        result = (rec.result or "").lower()
        if result not in ("hit", "miss", "push", "void"):
            continue

        total_bets += 1
        staked = rec.suggested_units
        net = _net_units_for(rec)
        units_staked += staked
        units_pnl += net

        if result == "hit":
            wins += 1
            cur_win += 1
            cur_loss = 0
            max_win = max(max_win, cur_win)
        elif result == "miss":
            losses += 1
            cur_loss += 1
            cur_win = 0
            max_loss = max(max_loss, cur_loss)
        else:
            pushes += 1

        sp = rec.sport
        sport_data.setdefault(sp, [])
        sport_data[sp].append((staked, net, result))

    roi_pct = (units_pnl / units_staked * 100.0) if units_staked > 0 else 0.0
    cash_pnl = units_pnl * cfg.unit_size
    cash_staked = units_staked * cfg.unit_size
    current_bankroll = cfg.bankroll + cash_pnl

    by_sport: dict[str, SportBreakdown] = {}
    for sp, rows in sport_data.items():
        sp_bets = len(rows)
        sp_wins = sum(1 for _, _, r in rows if r == "hit")
        sp_losses = sum(1 for _, _, r in rows if r == "miss")
        sp_staked = sum(s for s, _, _ in rows)
        sp_pnl = sum(p for _, p, _ in rows)
        sp_roi = (sp_pnl / sp_staked * 100.0) if sp_staked > 0 else 0.0
        by_sport[sp] = SportBreakdown(
            sport=sp, bets=sp_bets, wins=sp_wins, losses=sp_losses,
            units_staked=sp_staked, units_pnl=sp_pnl, roi_pct=sp_roi,
        )

    return BankrollSnapshot(
        starting=cfg.bankroll,
        unit_size=cfg.unit_size,
        total_bets=total_bets,
        wins=wins,
        losses=losses,
        pushes=pushes,
        units_staked=units_staked,
        units_pnl=units_pnl,
        roi_pct=roi_pct,
        cash_staked=cash_staked,
        cash_pnl=cash_pnl,
        current_bankroll=current_bankroll,
        current_win_streak=cur_win,
        current_loss_streak=cur_loss,
        max_win_streak=max_win,
        max_loss_streak=max_loss,
        by_sport=by_sport,
    )


# ---------------------------------------------------------------------------
# Dynamic staking helpers
# ---------------------------------------------------------------------------

_STOP_LOSS_THRESHOLD = 0.70   # halve unit size below 70% of starting bankroll
_PAUSE_THRESHOLD = 0.45       # stop betting below 45% of starting bankroll
_MAX_SCALE = 2.0              # never stake more than 2× starting unit size worth


def effective_bankroll() -> float:
    """Return the bankroll value to use for Kelly sizing.

    Reads current realized P&L and applies stop-loss rules:
      - Below 45% of starting → returns 0.0 (signals caller to skip betting)
      - Below 70% of starting → uses 50% of current bankroll (halved stakes)
      - Otherwise → uses current bankroll, capped at 2× starting

    Returns dollars (not units).
    """
    cfg = get_settings()
    snap = compute_bankroll()
    current = snap.current_bankroll
    starting = cfg.bankroll

    ratio = current / starting if starting > 0 else 1.0

    if ratio < _PAUSE_THRESHOLD:
        return 0.0

    if ratio < _STOP_LOSS_THRESHOLD:
        # Halve effective bankroll to cut stakes
        effective = current * 0.5
    else:
        effective = current

    # Never exceed 2× starting bankroll's worth of Kelly pressure
    return min(effective, starting * _MAX_SCALE)
