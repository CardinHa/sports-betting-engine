"""MLB team Elo rating engine.

Mirrors the UFC fighter Elo system but adapted for team sports:
  - K-factor: 20 (teams play 162 games; smaller K avoids overreaction)
  - MoV multiplier: 1.0 + min(run_diff - 1, 4) * 0.075  → [1.0, 1.30]
  - Season regression: each new season, regress 30% toward 1500
  - Starting Elo: 1500 for all teams

GameEloSnapshot stores pre-game Elo for zero-leakage use during training.
Current TeamElo is used for upcoming games.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
from sqlalchemy import select

from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Game, GameEloSnapshot, TeamElo

log = get_logger(__name__)

_DEFAULT_ELO = 1500.0
_K = 20.0
_SEASON_REGRESS = 0.30  # regress 30% toward mean each new season


def _k_factor() -> float:
    return _K


def _mov_multiplier(run_diff: int) -> float:
    """Scale K-factor by margin of victory. Run diff is absolute value."""
    return 1.0 + min(run_diff - 1, 4) * 0.075


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def _new_ratings(
    rating_a: float,
    rating_b: float,
    a_won: bool,
    run_diff: int,
) -> tuple[float, float]:
    exp_a = _expected(rating_a, rating_b)
    score_a = 1.0 if a_won else 0.0
    mov = _mov_multiplier(abs(run_diff))
    k = _k_factor() * mov
    new_a = rating_a + k * (score_a - exp_a)
    new_b = rating_b + k * ((1.0 - score_a) - (1.0 - exp_a))
    return new_a, new_b


def compute_all_team_elo(verbose: bool = True) -> dict[str, float]:
    """Recompute Elo from all settled MLB games in chronological order.

    Deletes and rebuilds GameEloSnapshot + TeamElo.
    Returns {team_code: elo} mapping of final ratings.
    """
    with session_scope() as s:
        # Wipe existing snapshots and ratings
        s.query(GameEloSnapshot).delete()
        s.query(TeamElo).delete()
        s.flush()

        games = s.execute(
            select(Game, ActualResult)
            .join(ActualResult, Game.id == ActualResult.game_id)
            .where(Game.sport == "MLB")
            .where(ActualResult.status == "final")
            .order_by(Game.start_time_utc)
        ).all()

        if not games:
            log.info("mlb_elo_no_games")
            return {}

        elos: dict[str, float] = {}
        counts: dict[str, int] = {}
        peak: dict[str, float] = {}
        prev_season: Optional[int] = None
        now = datetime.now(tz=timezone.utc)
        snapshots: list[dict] = []

        for game, result in games:
            season = game.start_time_utc.year

            # Season regression at each new MLB season
            if prev_season is not None and season != prev_season:
                for code in list(elos.keys()):
                    elos[code] = _DEFAULT_ELO + (1.0 - _SEASON_REGRESS) * (elos[code] - _DEFAULT_ELO)
                if verbose:
                    log.info("mlb_elo_season_regression", from_season=prev_season, to_season=season)
            prev_season = season

            home = game.home_team
            away = game.away_team
            home_elo = elos.get(home, _DEFAULT_ELO)
            away_elo = elos.get(away, _DEFAULT_ELO)

            # Snapshot pre-game Elos
            snapshots.append({"game_id": game.id, "team_code": home, "elo_before": home_elo})
            snapshots.append({"game_id": game.id, "team_code": away, "elo_before": away_elo})

            run_diff = (result.home_score or 0) - (result.away_score or 0)
            home_won = run_diff > 0

            new_home, new_away = _new_ratings(home_elo, away_elo, home_won, abs(run_diff))

            # Fill elo_after into last two snapshot entries
            snapshots[-2]["elo_after"] = new_home
            snapshots[-1]["elo_after"] = new_away

            elos[home] = new_home
            elos[away] = new_away
            counts[home] = counts.get(home, 0) + 1
            counts[away] = counts.get(away, 0) + 1
            peak[home] = max(peak.get(home, _DEFAULT_ELO), new_home)
            peak[away] = max(peak.get(away, _DEFAULT_ELO), new_away)

        # Bulk insert snapshots
        s.bulk_insert_mappings(GameEloSnapshot, [
            {
                "game_id": snap["game_id"],
                "team_code": snap["team_code"],
                "elo_before": snap["elo_before"],
                "elo_after": snap["elo_after"],
            }
            for snap in snapshots
        ])

        # Upsert final TeamElo
        for code, elo in elos.items():
            s.add(TeamElo(
                team_code=code,
                elo=round(elo, 2),
                peak_elo=round(peak.get(code, elo), 2),
                games_counted=counts.get(code, 0),
                season=prev_season,
                updated_at=now,
            ))

    n_games = len(games)
    n_teams = len(elos)
    if verbose:
        log.info("mlb_elo_complete", games=n_games, teams=n_teams)
        top = sorted(elos.items(), key=lambda x: -x[1])[:10]
        for rank, (code, elo) in enumerate(top, 1):
            log.info("mlb_elo_top", rank=rank, team=code, elo=round(elo, 1))

    return elos


def get_team_elo(team_code: str) -> float:
    """Return current Elo for a team (live games; falls back to 1500)."""
    with session_scope() as s:
        row = s.query(TeamElo).filter(TeamElo.team_code == team_code).first()
        return row.elo if row else _DEFAULT_ELO


def get_elo_before_game(game_id: int, team_code: str) -> float:
    """Return pre-game Elo from snapshot (historical; no leakage)."""
    with session_scope() as s:
        snap = s.query(GameEloSnapshot).filter(
            GameEloSnapshot.game_id == game_id,
            GameEloSnapshot.team_code == team_code,
        ).first()
        if snap is not None:
            return snap.elo_before
        row = s.query(TeamElo).filter(TeamElo.team_code == team_code).first()
        return row.elo if row else _DEFAULT_ELO


def elo_features(
    home_team: str,
    away_team: str,
    *,
    game_id: int | None = None,
) -> dict[str, float]:
    """Return home_elo, away_elo, elo_diff for a matchup.

    Uses snapshot when game_id is provided (historical, no leakage).
    Falls back to current TeamElo for upcoming games.
    """
    if game_id is not None:
        home_elo = get_elo_before_game(game_id, home_team)
        away_elo = get_elo_before_game(game_id, away_team)
    else:
        home_elo = get_team_elo(home_team)
        away_elo = get_team_elo(away_team)

    return {
        "home_elo": round(home_elo, 2),
        "away_elo": round(away_elo, 2),
        "elo_diff": round(home_elo - away_elo, 2),
    }
