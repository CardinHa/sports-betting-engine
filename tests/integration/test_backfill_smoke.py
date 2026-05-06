"""Smoke test for sbx backfill — Phase 2 of Wave 2 LightGBM plan.

Uses monkeypatching to avoid real API calls. Verifies:
- Schedule, results, and feature rows are created in the DB
- Non-zero home_sp_era and away_sp_era are stored
- Idempotency: a second backfill call for the same range is a no-op
"""
from __future__ import annotations

import os
from datetime import date, datetime, timezone

import pytest

from sbx.data.db import migrate, session_scope
from sbx.data.schema import ActualResult, Feature, Game
from sqlalchemy import select


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_HOME = "NYY"
_AWAY = "BOS"
_GAME_DATE = date(2024, 4, 2)
_GAME_EXT_ID = "MLB-747001"

_FAKE_GAME_DTO_DICT = {
    "sport": "MLB",
    "ext_id": _GAME_EXT_ID,
    "home_team": _HOME,
    "away_team": _AWAY,
    "start_time_utc": datetime(_GAME_DATE.year, _GAME_DATE.month, _GAME_DATE.day, 18, 5, tzinfo=timezone.utc),
    "venue": "Yankee Stadium",
    "status": "final",
    "source": "mlb_statsapi",
    "raw": None,
}

_FAKE_RESULT_DICT = {
    "ext_id": _GAME_EXT_ID,
    "home_score": 5,
    "away_score": 3,
    "status": "final",
    "source": "mlb_statsapi",
    "innings_played": 9.0,
}


def _make_fake_build_features():
    """Return a fake build_features that emits realistic non-zero SP ERAs."""
    from sbx.schemas import FeatureSetDTO

    def fake(game, odds_map, as_of=None, game_db_id=0):
        return FeatureSetDTO(
            game_id=game_db_id,
            sport="MLB",
            features={
                "home_sp_era": 2.80,
                "home_sp_fip": 3.10,
                "home_sp_k9": 10.2,
                "home_sp_bb9": 2.1,
                "home_sp_ip": 5.5,
                "home_bp_era": 3.80,
                "home_bp_fip": 3.60,
                "home_lineup_woba": 0.340,
                "home_lineup_iso": 0.185,
                "home_lineup_k_pct": 0.220,
                "away_sp_era": 3.50,
                "away_sp_fip": 3.80,
                "away_sp_k9": 9.1,
                "away_sp_bb9": 2.9,
                "away_sp_ip": 5.2,
                "away_bp_era": 4.10,
                "away_bp_fip": 4.20,
                "away_lineup_woba": 0.315,
                "away_lineup_iso": 0.155,
                "away_lineup_k_pct": 0.240,
                "temp_f": 68.0,
                "wind_mph": 5.0,
                "wind_dir": 180.0,
                "precip_prob": 0.05,
                "humidity": 55.0,
                "is_night": 1.0,
            },
            computed_at_utc=datetime.now(tz=timezone.utc),
        )

    return fake


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_backfill_smoke(tmp_path, monkeypatch):
    """Backfill a single day and assert feature rows with non-zero SP ERAs."""
    # Point the DB at a temp file so test is isolated
    monkeypatch.setenv("SBX_DB_PATH", str(tmp_path / "test.db"))
    os.environ["SBX_DB_PATH"] = str(tmp_path / "test.db")
    migrate()

    # Patch schedule provider
    from sbx.schemas import GameDTO, GameResultDTO
    fake_game = GameDTO(**_FAKE_GAME_DTO_DICT)
    fake_result = GameResultDTO(**_FAKE_RESULT_DICT)

    class FakeSched:
        def fetch_schedule(self, on_date):
            if on_date == _GAME_DATE:
                return [fake_game]
            return []

    class FakeResults:
        def fetch_results(self, on_date):
            if on_date == _GAME_DATE:
                return [fake_result]
            return []

    import sbx.pipelines.backfill_mlb as mod

    monkeypatch.setattr(mod, "build_features", _make_fake_build_features())

    from sbx.providers.base import provider_registry
    provider_registry.register("schedule", "MLB", FakeSched())
    provider_registry.register("results", "MLB", FakeResults())

    from sbx.pipelines.backfill_mlb import backfill_mlb_range
    result = backfill_mlb_range(_GAME_DATE, _GAME_DATE)

    assert result.dates_processed == 1
    assert result.games_processed >= 1
    assert result.features_stored > 0
    assert not result.errors

    # Assert DB state
    with session_scope() as s:
        game = s.scalar(select(Game).where(Game.ext_id == _GAME_EXT_ID))
        assert game is not None, "Game not in DB"

        actual = s.scalar(select(ActualResult).where(ActualResult.game_id == game.id))
        assert actual is not None
        assert actual.home_score == 5

        feats = s.scalars(select(Feature).where(Feature.game_id == game.id)).all()
        feat_map = {f.feature_key: f.feature_value for f in feats}
        assert feat_map.get("home_sp_era", 0.0) != 4.5, "SP ERA should be non-default"
        assert feat_map.get("away_sp_era", 0.0) != 4.5, "Away SP ERA should be non-default"
        assert feat_map["home_sp_era"] == pytest.approx(2.80, abs=0.01)
        assert feat_map["away_sp_era"] == pytest.approx(3.50, abs=0.01)


def test_backfill_idempotent(tmp_path, monkeypatch):
    """Second backfill for same range skips already-backfilled dates."""
    monkeypatch.setenv("SBX_DB_PATH", str(tmp_path / "test.db"))
    os.environ["SBX_DB_PATH"] = str(tmp_path / "test.db")
    migrate()

    from sbx.schemas import GameDTO, GameResultDTO
    fake_game = GameDTO(**_FAKE_GAME_DTO_DICT)
    fake_result = GameResultDTO(**_FAKE_RESULT_DICT)
    call_count = {"schedule": 0}

    class FakeSched:
        def fetch_schedule(self, on_date):
            call_count["schedule"] += 1
            return [fake_game] if on_date == _GAME_DATE else []

    class FakeResults:
        def fetch_results(self, on_date):
            return [fake_result] if on_date == _GAME_DATE else []

    import sbx.pipelines.backfill_mlb as mod
    monkeypatch.setattr(mod, "build_features", _make_fake_build_features())

    from sbx.providers.base import provider_registry
    provider_registry.register("schedule", "MLB", FakeSched())
    provider_registry.register("results", "MLB", FakeResults())

    from sbx.pipelines.backfill_mlb import backfill_mlb_range

    # First run
    r1 = backfill_mlb_range(_GAME_DATE, _GAME_DATE)
    assert r1.games_processed == 1

    # Second run — should skip
    r2 = backfill_mlb_range(_GAME_DATE, _GAME_DATE)
    assert r2.dates_skipped == 1
    assert r2.games_processed == 0
