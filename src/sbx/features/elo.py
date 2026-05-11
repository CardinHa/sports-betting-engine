"""UFC Elo rating engine.

K-factor schedule:
  - First 5 bouts: K=40  (high uncertainty, allow fast movement)
  - Bouts 6-15:   K=32
  - Bouts 16+:    K=20  (established fighters, stable rating)

Margin-of-victory multiplier:
  - KO/TKO:  1.3
  - SUB:     1.2
  - DEC:     1.0
  - NC/DQ:   0.0  (no Elo change)

Starting Elo: 1500 for all fighters.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sbx.data.db import session_scope
from sbx.data.schema import Bout, BoutEloSnapshot, BoutResult, Fighter, FighterElo


_DEFAULT_ELO = 1500.0


def _k_factor(bouts_played: int) -> float:
    if bouts_played < 5:
        return 40.0
    if bouts_played < 15:
        return 32.0
    return 20.0


def _mov_multiplier(method: str | None) -> float:
    if method is None:
        return 1.0
    m = method.upper()
    if m in ("KO", "TKO"):
        return 1.3
    if m == "SUB":
        return 1.2
    if m in ("NC", "DQ"):
        return 0.0
    return 1.0  # DEC or unknown


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _new_ratings(
    elo_a: float,
    elo_b: float,
    bouts_a: int,
    bouts_b: int,
    a_won: bool,
    method: str | None,
) -> tuple[float, float]:
    """Return (new_elo_a, new_elo_b)."""
    mov = _mov_multiplier(method)
    if mov == 0.0:
        return elo_a, elo_b
    exp_a = _expected(elo_a, elo_b)
    exp_b = 1.0 - exp_a
    score_a = 1.0 if a_won else 0.0
    score_b = 1.0 - score_a
    k_a = _k_factor(bouts_a)
    k_b = _k_factor(bouts_b)
    new_a = elo_a + k_a * mov * (score_a - exp_a)
    new_b = elo_b + k_b * mov * (score_b - exp_b)
    return new_a, new_b


def compute_all_elo(verbose: bool = False) -> dict[int, float]:
    """Recompute Elo for every fighter from scratch, in chronological order.

    Writes FighterElo (current rating) and BoutEloSnapshot (pre/post per bout).
    Returns mapping fighter_id -> final elo.
    """
    with session_scope() as s:
        # Clear existing Elo data so we can recompute cleanly
        s.query(BoutEloSnapshot).delete()
        s.query(FighterElo).delete()
        s.flush()

        bouts = (
            s.query(Bout)
            .filter(Bout.status == "completed")
            .order_by(Bout.event_date)
            .all()
        )
        results = {br.bout_id: br for br in s.query(BoutResult).all()}

        elo: dict[int, float] = {}
        peak: dict[int, float] = {}
        bouts_counted: dict[int, int] = {}
        last_fight_date: dict[int, datetime] = {}

        snapshots: list[BoutEloSnapshot] = []

        def _apply_inactivity_decay(current_elo: float, fighter_id: int, event_date: datetime) -> float:
            """Decay Elo toward 1500 for fighters inactive > 18 months."""
            prior = last_fight_date.get(fighter_id)
            if prior is None:
                return current_elo
            days_inactive = (event_date - prior).days
            if days_inactive > 548:  # 18 months
                decay = 0.90  # pull 10% toward 1500 per 18-month gap
                return current_elo * decay + _DEFAULT_ELO * (1 - decay)
            return current_elo

        for bout in bouts:
            br = results.get(bout.id)
            if br is None:
                continue

            fa_id = bout.fighter_a_id
            fb_id = bout.fighter_b_id

            elo_a = _apply_inactivity_decay(elo.get(fa_id, _DEFAULT_ELO), fa_id, bout.event_date)
            elo_b = _apply_inactivity_decay(elo.get(fb_id, _DEFAULT_ELO), fb_id, bout.event_date)
            bc_a = bouts_counted.get(fa_id, 0)
            bc_b = bouts_counted.get(fb_id, 0)

            a_won = br.winner_id == fa_id
            b_won = br.winner_id == fb_id

            # NC/DQ — no change (winner_id may be None)
            if br.winner_id is None:
                method_upper = (br.method or "").upper()
                new_a, new_b = _new_ratings(elo_a, elo_b, bc_a, bc_b, False, method_upper or "NC")
            else:
                new_a, new_b = _new_ratings(elo_a, elo_b, bc_a, bc_b, a_won, br.method)

            snapshots.append(BoutEloSnapshot(
                bout_id=bout.id,
                fighter_id=fa_id,
                elo_before=elo_a,
                elo_after=new_a,
            ))
            snapshots.append(BoutEloSnapshot(
                bout_id=bout.id,
                fighter_id=fb_id,
                elo_before=elo_b,
                elo_after=new_b,
            ))

            elo[fa_id] = new_a
            elo[fb_id] = new_b
            peak[fa_id] = max(peak.get(fa_id, _DEFAULT_ELO), new_a)
            peak[fb_id] = max(peak.get(fb_id, _DEFAULT_ELO), new_b)
            bouts_counted[fa_id] = bc_a + 1
            bouts_counted[fb_id] = bc_b + 1
            last_fight_date[fa_id] = bout.event_date
            last_fight_date[fb_id] = bout.event_date

        now = datetime.now(tz=timezone.utc)
        # Bulk-insert snapshots
        for snap in snapshots:
            s.add(snap)

        # Upsert FighterElo rows
        fighter_ids = set(elo) | set(bouts_counted)
        for fid in fighter_ids:
            row = FighterElo(
                fighter_id=fid,
                elo=elo.get(fid, _DEFAULT_ELO),
                peak_elo=peak.get(fid, _DEFAULT_ELO),
                bouts_counted=bouts_counted.get(fid, 0),
                updated_at=now,
            )
            s.add(row)

        if verbose:
            print(f"  Computed Elo for {len(fighter_ids)} fighters across {len(bouts)} bouts")

    return elo


def get_elo_before_bout(bout_id: int, fighter_id: int) -> float | None:
    """Return pre-fight Elo for a specific fighter in a bout, or None if missing."""
    with session_scope() as s:
        snap = (
            s.query(BoutEloSnapshot)
            .filter(
                BoutEloSnapshot.bout_id == bout_id,
                BoutEloSnapshot.fighter_id == fighter_id,
            )
            .first()
        )
        return snap.elo_before if snap else None


def get_fighter_elo(fighter_id: int) -> float:
    """Return current Elo for a fighter (1500 if not found)."""
    with session_scope() as s:
        row = s.query(FighterElo).filter(FighterElo.fighter_id == fighter_id).first()
        return row.elo if row else _DEFAULT_ELO
