"""UFC matchup and form features.

All features are computed from DB history as of the bout date —
no future leakage.  Features are matchup-aware (fighter_a vs fighter_b)
with differential signals where meaningful.

Feature keys (prefix "a_" = fighter_a, "b_" = fighter_b):
  Physical:
    reach_diff, height_diff         (a - b, inches)
    a_reach, b_reach                (raw inches, NaN if unknown)
    stance_oa                       (1 if orthodox vs southpaw matchup)
    a_age, b_age                    (age at fight date, years; 30.0 if unknown)

  Career rolling (last 5 bouts):
    a_win_rate_5, b_win_rate_5      (fraction of last 5 won)
    a_ko_rate_5, b_ko_rate_5        (KO/TKO wins in last 5)
    a_sub_rate_5, b_sub_rate_5      (SUB wins in last 5)
    a_kd_avg_5, b_kd_avg_5         (avg knockdowns landed per fight)
    a_sig_acc_5, b_sig_acc_5        (sig_landed / sig_attempted)
    a_td_acc_5, b_td_acc_5          (td_landed / td_attempted)
    a_td_def_5, b_td_def_5          (1 - opp_td_acc against them)
    a_ctrl_avg_5, b_ctrl_avg_5      (avg ctrl seconds per fight)

  Momentum:
    a_win_streak, b_win_streak      (consecutive wins entering fight, capped 10)
    a_loss_streak, b_loss_streak    (consecutive losses entering fight, capped 10)
    a_finishes_conceded_5           (times stopped by KO/TKO or SUB in last 5 — chin/durability)
    b_finishes_conceded_5

  Context:
    a_days_rest, b_days_rest        (days since last bout, capped 365)
    is_title_fight                  (0/1)
    is_5round                       (0/1)
    experience_diff                 (a_bouts - b_bouts, career)
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select

from sbx.data.db import session_scope
from sbx.data.schema import Bout, BoutEloSnapshot, BoutResult, BoutStats, Fighter, FighterElo

_MAX_BOUTS = 5         # rolling window
_REST_CAP = 365        # days
_STREAK_CAP = 10       # cap consecutive-win streak feature


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_div(a: Optional[float], b: Optional[float], default: float = 0.0) -> float:
    if a is None or b is None or b == 0:
        return default
    return a / b


def _fighter_history(fighter_id: int, before: datetime) -> list[dict]:
    """Return the last _MAX_BOUTS completed bouts for a fighter, newest first."""
    with session_scope() as s:
        bouts = list(s.scalars(
            select(Bout)
            .where(
                ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
                Bout.event_date < before,
                Bout.status == "completed",
            )
            .order_by(Bout.event_date.desc())
            .limit(_MAX_BOUTS)
        ))

        rows = []
        for bout in bouts:
            result = s.scalar(select(BoutResult).where(BoutResult.bout_id == bout.id))
            stats = s.scalar(
                select(BoutStats).where(
                    BoutStats.bout_id == bout.id,
                    BoutStats.fighter_id == fighter_id,
                )
            )
            opp_id = bout.fighter_b_id if bout.fighter_a_id == fighter_id else bout.fighter_a_id
            opp_stats = s.scalar(
                select(BoutStats).where(
                    BoutStats.bout_id == bout.id,
                    BoutStats.fighter_id == opp_id,
                )
            )
            rows.append({
                "bout_id": bout.id,
                "date": bout.event_date,
                "won": result is not None and result.winner_id == fighter_id,
                "method": result.method if result else None,
                "stats": stats,
                "opp_stats": opp_stats,
            })
        return rows


def _consecutive_streak(fighter_id: int, before: datetime, *, wins: bool) -> int:
    """Count consecutive wins (wins=True) or losses (wins=False) entering this fight."""
    with session_scope() as s:
        bouts = list(s.scalars(
            select(Bout)
            .where(
                ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
                Bout.event_date < before,
                Bout.status == "completed",
            )
            .order_by(Bout.event_date.desc())
            .limit(_STREAK_CAP + 1)
        ))

        streak = 0
        for bout in bouts:
            result = s.scalar(select(BoutResult).where(BoutResult.bout_id == bout.id))
            fighter_won = result is not None and result.winner_id == fighter_id
            if fighter_won == wins:
                streak += 1
            else:
                break
    return min(streak, _STREAK_CAP)


def _win_streak(fighter_id: int, before: datetime) -> int:
    return _consecutive_streak(fighter_id, before, wins=True)


def _loss_streak(fighter_id: int, before: datetime) -> int:
    return _consecutive_streak(fighter_id, before, wins=False)


def _career_bout_count(fighter_id: int, before: datetime) -> int:
    with session_scope() as s:
        return s.scalar(
            select(func.count(Bout.id)).where(
                ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
                Bout.event_date < before,
                Bout.status == "completed",
            )
        ) or 0


def _last_bout_date(fighter_id: int, before: datetime) -> Optional[datetime]:
    with session_scope() as s:
        bout = s.scalar(
            select(Bout)
            .where(
                ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
                Bout.event_date < before,
                Bout.status == "completed",
            )
            .order_by(Bout.event_date.desc())
            .limit(1)
        )
    return bout.event_date if bout else None


def _rolling_features(history: list[dict], prefix: str) -> dict[str, float]:
    n = len(history)
    if n == 0:
        return {
            f"{prefix}win_rate_5": 0.5,
            f"{prefix}ko_rate_5": 0.15,
            f"{prefix}sub_rate_5": 0.10,
            f"{prefix}kd_avg_5": 0.0,
            f"{prefix}finishes_conceded_5": 0.10,
            f"{prefix}sig_acc_5": 0.45,
            f"{prefix}td_acc_5": 0.35,
            f"{prefix}td_def_5": 0.65,
            f"{prefix}ctrl_avg_5": 30.0,
        }

    wins = sum(1 for r in history if r["won"])
    ko_wins = sum(1 for r in history if r["method"] == "KO/TKO" and r["won"])
    sub_wins = sum(1 for r in history if r["method"] == "SUB" and r["won"])
    finishes_conceded = sum(
        1 for r in history
        if not r["won"] and r["method"] in ("KO/TKO", "SUB")
    )
    kd = sum((r["stats"].knockdowns or 0) for r in history if r["stats"])

    sig_landed = sum((r["stats"].sig_strikes_landed or 0) for r in history if r["stats"])
    sig_att = sum((r["stats"].sig_strikes_attempted or 0) for r in history if r["stats"])
    td_landed = sum((r["stats"].takedowns_landed or 0) for r in history if r["stats"])
    td_att = sum((r["stats"].takedowns_attempted or 0) for r in history if r["stats"])
    opp_td_landed = sum((r["opp_stats"].takedowns_landed or 0) for r in history if r["opp_stats"])
    opp_td_att = sum((r["opp_stats"].takedowns_attempted or 0) for r in history if r["opp_stats"])
    ctrl = sum((r["stats"].ctrl_seconds or 0) for r in history if r["stats"])

    return {
        f"{prefix}win_rate_5": wins / n,
        f"{prefix}ko_rate_5": ko_wins / n,
        f"{prefix}sub_rate_5": sub_wins / n,
        f"{prefix}kd_avg_5": kd / n,
        f"{prefix}finishes_conceded_5": finishes_conceded / n,
        f"{prefix}sig_acc_5": _safe_div(sig_landed, sig_att, 0.45),
        f"{prefix}td_acc_5": _safe_div(td_landed, td_att, 0.35),
        f"{prefix}td_def_5": 1.0 - _safe_div(opp_td_landed, opp_td_att, 0.35),
        f"{prefix}ctrl_avg_5": ctrl / n,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _avg_opponent_elo(session, fighter_id: int, before: datetime, n: int = 5) -> float:
    """Return the average Elo of the last ``n`` opponents faced by this fighter.

    Uses the pre-fight BoutEloSnapshot for the opponent when available; falls
    back to the opponent's current FighterElo row; defaults to 1500 if neither
    exists.  Returns 1500.0 if the fighter has no prior completed bouts.
    """
    _DEFAULT = 1500.0
    bouts = list(session.scalars(
        select(Bout)
        .where(
            ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
            Bout.event_date < before,
            Bout.status == "completed",
        )
        .order_by(Bout.event_date.desc())
        .limit(n)
    ))
    if not bouts:
        return _DEFAULT

    opp_elos: list[float] = []
    for bout in bouts:
        opp_id = bout.fighter_b_id if bout.fighter_a_id == fighter_id else bout.fighter_a_id
        # Prefer the pre-fight snapshot for the opponent in that bout
        snap = (
            session.query(BoutEloSnapshot)
            .filter(
                BoutEloSnapshot.bout_id == bout.id,
                BoutEloSnapshot.fighter_id == opp_id,
            )
            .first()
        )
        if snap is not None:
            opp_elos.append(snap.elo_before)
        else:
            row = session.query(FighterElo).filter(FighterElo.fighter_id == opp_id).first()
            opp_elos.append(row.elo if row else _DEFAULT)

    return float(sum(opp_elos) / len(opp_elos)) if opp_elos else _DEFAULT


def _elo_for_bout(bout_id: int | None, fighter_id: int) -> float:
    """Return pre-fight Elo for a fighter.

    Uses BoutEloSnapshot when bout_id is known (historical bouts, no leakage).
    Falls back to current FighterElo for upcoming / unsnapshotted bouts.
    """
    _DEFAULT = 1500.0
    with session_scope() as s:
        if bout_id is not None:
            snap = (
                s.query(BoutEloSnapshot)
                .filter(
                    BoutEloSnapshot.bout_id == bout_id,
                    BoutEloSnapshot.fighter_id == fighter_id,
                )
                .first()
            )
            if snap is not None:
                return snap.elo_before
        row = s.query(FighterElo).filter(FighterElo.fighter_id == fighter_id).first()
        return row.elo if row else _DEFAULT


def matchup_features(
    fighter_a_id: int,
    fighter_b_id: int,
    bout_date: datetime,
    is_title_fight: bool = False,
    scheduled_rounds: int = 3,
    bout_id: int | None = None,
) -> dict[str, float]:
    """Return feature dict for a UFC bout as of bout_date."""
    # DB stores event_date as naive UTC; strip tzinfo so subtraction doesn't crash.
    if bout_date.tzinfo is not None:
        bout_date = bout_date.replace(tzinfo=None)

    with session_scope() as s:
        fa = s.get(Fighter, fighter_a_id)
        fb = s.get(Fighter, fighter_b_id)

    feats: dict[str, float] = {}

    # --- Physical ---
    a_reach = fa.reach_in if fa else None
    b_reach = fb.reach_in if fb else None
    a_height = fa.height_in if fa else None
    b_height = fb.height_in if fb else None
    a_stance = (fa.stance or "").lower() if fa else ""
    b_stance = (fb.stance or "").lower() if fb else ""

    feats["reach_diff"] = (a_reach - b_reach) if (a_reach and b_reach) else 0.0
    feats["height_diff"] = (a_height - b_height) if (a_height and b_height) else 0.0
    feats["a_reach"] = a_reach or 70.0
    feats["b_reach"] = b_reach or 70.0
    # Southpaw vs orthodox is a known stylistic advantage for southpaws
    feats["stance_oa"] = 1.0 if (
        ("orthodox" in a_stance and "southpaw" in b_stance) or
        ("southpaw" in a_stance and "orthodox" in b_stance)
    ) else 0.0

    def _age_at(dob, fight_date: datetime) -> float:
        if dob is None:
            return float("nan")  # missing, not fake-average
        return (fight_date - dob).days / 365.25

    feats["a_age"] = _age_at(fa.dob if fa else None, bout_date)
    feats["b_age"] = _age_at(fb.dob if fb else None, bout_date)

    # --- Rolling form ---
    hist_a = _fighter_history(fighter_a_id, bout_date)
    hist_b = _fighter_history(fighter_b_id, bout_date)
    feats.update(_rolling_features(hist_a, "a_"))
    feats.update(_rolling_features(hist_b, "b_"))

    # --- Rest days ---
    last_a = _last_bout_date(fighter_a_id, bout_date)
    last_b = _last_bout_date(fighter_b_id, bout_date)

    def rest_days(last: Optional[datetime]) -> float:
        if last is None:
            return 365.0  # debut / long layoff — conservative signal
        delta = (bout_date - last).days
        return float(min(delta, _REST_CAP))

    a_rest_days = rest_days(last_a)
    b_rest_days = rest_days(last_b)
    feats["a_days_rest"] = a_rest_days
    feats["b_days_rest"] = b_rest_days

    # Long-layoff binary: signals debut or extended inactivity (> 1 year)
    a_long_layoff = 1.0 if a_rest_days > 365 else 0.0
    b_long_layoff = 1.0 if b_rest_days > 365 else 0.0
    feats["a_long_layoff"] = a_long_layoff
    feats["b_long_layoff"] = b_long_layoff
    feats["long_layoff_diff"] = a_long_layoff - b_long_layoff

    # --- Experience + streak ---
    exp_a = _career_bout_count(fighter_a_id, bout_date)
    exp_b = _career_bout_count(fighter_b_id, bout_date)
    feats["experience_diff"] = float(exp_a - exp_b)
    feats["a_win_streak"] = float(_win_streak(fighter_a_id, bout_date))
    feats["b_win_streak"] = float(_win_streak(fighter_b_id, bout_date))
    feats["a_loss_streak"] = float(_loss_streak(fighter_a_id, bout_date))
    feats["b_loss_streak"] = float(_loss_streak(fighter_b_id, bout_date))

    # --- Elo ---
    a_elo = _elo_for_bout(bout_id, fighter_a_id)
    b_elo = _elo_for_bout(bout_id, fighter_b_id)
    feats["a_elo"] = a_elo
    feats["b_elo"] = b_elo
    feats["elo_diff"] = a_elo - b_elo

    # --- Opponent quality (strength-of-schedule proxy) ---
    with session_scope() as s:
        a_avg_opp_elo = _avg_opponent_elo(s, fighter_a_id, before=bout_date, n=5)
        b_avg_opp_elo = _avg_opponent_elo(s, fighter_b_id, before=bout_date, n=5)
    feats["a_avg_opp_elo"] = a_avg_opp_elo
    feats["b_avg_opp_elo"] = b_avg_opp_elo
    feats["opp_elo_diff"] = a_avg_opp_elo - b_avg_opp_elo

    # --- Context ---
    feats["is_title_fight"] = 1.0 if is_title_fight else 0.0
    feats["is_5round"] = 1.0 if scheduled_rounds >= 5 else 0.0

    return {k: round(v, 4) for k, v in feats.items()}


# Feature key list for walk_forward training (must be stable across versions).
# Removed zero-gain features from v4 importance audit:
#   stance_oa, a_sig_acc_5, a_td_acc_5, a_td_def_5,
#   b_sig_acc_5, b_td_acc_5, b_td_def_5, a_loss_streak, is_title_fight, is_5round
UFC_FEATURE_KEYS = [
    "reach_diff", "height_diff", "a_reach", "b_reach",
    "a_age", "b_age",
    "a_win_rate_5", "a_ko_rate_5", "a_sub_rate_5", "a_kd_avg_5",
    "a_finishes_conceded_5", "a_ctrl_avg_5",
    "b_win_rate_5", "b_ko_rate_5", "b_sub_rate_5", "b_kd_avg_5",
    "b_finishes_conceded_5", "b_ctrl_avg_5",
    "a_win_streak", "b_win_streak", "b_loss_streak",
    "a_days_rest", "b_days_rest", "experience_diff",
    "a_elo", "b_elo", "elo_diff",
    "a_long_layoff", "b_long_layoff", "long_layoff_diff",
    "a_avg_opp_elo", "b_avg_opp_elo", "opp_elo_diff",
]
