"""Unit tests for MlbStatsApiPlayerStats — Phase 1 of Wave 2 LightGBM plan.

All HTTP calls are intercepted via monkeypatch on mod.get_json so no real
network traffic is made.
"""
from __future__ import annotations

from datetime import date

import pytest

from sbx.providers import mlb_stats_player as mod

# ---------------------------------------------------------------------------
# Fixtures: fake API responses
# ---------------------------------------------------------------------------

_TEAMS = {
    "teams": [
        {"id": 121, "abbreviation": "NYM", "name": "New York Mets"},
        {"id": 147, "abbreviation": "NYY", "name": "New York Yankees"},
        {"id": 111, "abbreviation": "BOS", "name": "Boston Red Sox"},
    ]
}

_ROSTER_NYY = {
    "roster": [
        {
            "person": {"id": 660271, "fullName": "Gerrit Cole"},
            "position": {"abbreviation": "SP", "type": "Pitcher"},
        },
        {
            "person": {"id": 650556, "fullName": "Clay Holmes"},
            "position": {"abbreviation": "RP", "type": "Pitcher"},
        },
        {
            "person": {"id": 596019, "fullName": "Aaron Judge"},
            "position": {"abbreviation": "RF", "type": "Outfielder"},
        },
        {
            "person": {"id": 624413, "fullName": "Gleyber Torres"},
            "position": {"abbreviation": "2B", "type": "Infielder"},
        },
    ]
}

_SCHEDULE_WITH_PROBABLE = {
    "dates": [
        {
            "games": [
                {
                    "gamePk": 777001,
                    "teams": {
                        "home": {
                            "team": {"id": 147, "abbreviation": "NYY"},
                            "probablePitcher": {"id": 660271, "fullName": "Gerrit Cole"},
                        },
                        "away": {
                            "team": {"id": 111, "abbreviation": "BOS"},
                        },
                    },
                }
            ]
        }
    ]
}

_PITCHER_STATS_COLE = {
    "stats": [
        {
            "splits": [
                {
                    "stat": {
                        "era": "2.80",
                        "inningsPitched": "90.0",
                        "strikeOuts": 110,
                        "baseOnBalls": 20,
                        "homeRuns": 8,
                        "hitBatsmen": 3,
                        "gamesStarted": 18,
                    }
                }
            ]
        }
    ]
}

_BULLPEN_STATS_HOLMES = {
    "stats": [
        {
            "splits": [
                {
                    "stat": {
                        "era": "3.50",
                        "inningsPitched": "30.0",
                        "strikeOuts": 35,
                        "baseOnBalls": 12,
                        "homeRuns": 3,
                        "hitBatsmen": 2,
                        "gamesStarted": 0,
                    }
                }
            ]
        }
    ]
}

_BATTER_STATS = {
    "stats": [
        {
            "splits": [
                {
                    "stat": {
                        "avg": ".290",
                        "obp": ".400",
                        "slg": ".580",
                        "atBats": 120,
                        "strikeOuts": 35,
                    }
                }
            ]
        }
    ]
}


def _make_fake_get_json(sp_id: int = 660271, rp_ids: list[int] | None = None):
    """Return a fake get_json function that routes by URL."""
    rp_ids = rp_ids or [650556]

    def fake(url: str, *, params=None, cache_dir=None, ttl=900.0) -> dict:
        if "/teams" in url and f"/teams/" not in url.split("statsapi.mlb.com")[1]:
            # /api/v1/teams — team lookup
            return _TEAMS
        if "/roster" in url:
            return _ROSTER_NYY
        if "/schedule" in url:
            return _SCHEDULE_WITH_PROBABLE
        if "/people/" in url:
            # Extract player ID from URL
            pid_str = url.rstrip("/").split("/people/")[1].split("/")[0]
            pid = int(pid_str)
            if pid == sp_id:
                return _PITCHER_STATS_COLE
            if pid in rp_ids:
                return _BULLPEN_STATS_HOLMES
            # Batters
            return _BATTER_STATS
        return {}

    return fake


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fetch_recent_returns_sp_with_non_zero_era(monkeypatch):
    monkeypatch.setattr(mod, "get_json", _make_fake_get_json())
    provider = mod.MlbStatsApiPlayerStats()
    players = provider.fetch_recent("NYY", date(2024, 9, 30))

    sp_list = [p for p in players if p.position == "SP"]
    assert sp_list, "Expected at least one SP in result"
    sp = sp_list[0]
    assert abs(sp.stats["era_30d"] - 2.80) < 0.05, f"SP ERA mismatch: {sp.stats['era_30d']}"
    assert sp.stats["k_per_9_30d"] > 0
    assert sp.stats["bb_per_9_30d"] > 0
    assert sp.stats["ip_per_start"] > 0
    assert sp.stats["fip_30d"] > 0


def test_fetch_recent_returns_bullpen(monkeypatch):
    monkeypatch.setattr(mod, "get_json", _make_fake_get_json())
    provider = mod.MlbStatsApiPlayerStats()
    players = provider.fetch_recent("NYY", date(2024, 9, 30))

    rp_list = [p for p in players if p.position == "RP"]
    assert rp_list, "Expected bullpen RP in result"
    rp = rp_list[0]
    assert abs(rp.stats["bullpen_era_30d"] - 3.50) < 0.05
    assert rp.stats["bullpen_fip_30d"] > 0


def test_fetch_recent_returns_batters(monkeypatch):
    monkeypatch.setattr(mod, "get_json", _make_fake_get_json())
    provider = mod.MlbStatsApiPlayerStats()
    players = provider.fetch_recent("NYY", date(2024, 9, 30))

    batters = [p for p in players if p.position == "B"]
    assert batters, "Expected batters in result"
    b = batters[0]
    assert 0.0 < b.stats["woba_30d"] < 1.0
    assert b.stats["iso_30d"] >= 0.0
    assert 0.0 <= b.stats["k_pct_30d"] <= 1.0


def test_fetch_recent_unknown_team_returns_empty(monkeypatch):
    def fake_no_team(url, *, params=None, cache_dir=None, ttl=900.0):
        if "/teams" in url and "/teams/" not in url.split("statsapi.mlb.com")[1]:
            return {"teams": []}
        return {}

    monkeypatch.setattr(mod, "get_json", fake_no_team)
    provider = mod.MlbStatsApiPlayerStats()
    result = provider.fetch_recent("XYZ", date(2024, 9, 30))
    assert result == []


def test_fetch_recent_no_probable_pitcher_still_returns_batters(monkeypatch):
    def fake_no_sp(url, *, params=None, cache_dir=None, ttl=900.0):
        if "/teams" in url and "/teams/" not in url.split("statsapi.mlb.com")[1]:
            return _TEAMS
        if "/roster" in url:
            return _ROSTER_NYY
        if "/schedule" in url:
            return {"dates": [{"games": [{"gamePk": 1, "teams": {
                "home": {"team": {"id": 147, "abbreviation": "NYY"}},
                "away": {"team": {"id": 111}},
            }}]}]}
        if "/people/" in url:
            return _BATTER_STATS
        return {}

    monkeypatch.setattr(mod, "get_json", fake_no_sp)
    provider = mod.MlbStatsApiPlayerStats()
    players = provider.fetch_recent("NYY", date(2024, 9, 30))
    batters = [p for p in players if p.position == "B"]
    assert batters, "Batters should still be fetched even without a probable SP"
    sp_list = [p for p in players if p.position == "SP"]
    assert not sp_list, "Should have no SP when probable pitcher is absent"


def test_season_of_falls_back_before_march(monkeypatch):
    # January as_of should use prior season
    assert mod._season_of(date(2024, 1, 15)) == 2023


def test_season_of_returns_current_after_march():
    assert mod._season_of(date(2024, 4, 1)) == 2024


def test_sp_era_source_field(monkeypatch):
    monkeypatch.setattr(mod, "get_json", _make_fake_get_json())
    provider = mod.MlbStatsApiPlayerStats()
    players = provider.fetch_recent("NYY", date(2024, 9, 30))
    for p in players:
        assert p.source == "mlb_statsapi"
        assert p.team_code == "NYY"
