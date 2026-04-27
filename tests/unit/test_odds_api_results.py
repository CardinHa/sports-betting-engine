from __future__ import annotations

from datetime import date

import pytest

from sbx.providers import odds_api as mod
from sbx.providers.odds_api import (
    OddsApiResultsProvider,
    TennisOddsApiResultsProvider,
)


_NBA_SCORES = [
    {
        "id": "abc123",
        "sport_key": "basketball_nba",
        "commence_time": "2026-04-26T23:30:00Z",
        "completed": True,
        "home_team": "Boston Celtics",
        "away_team": "Miami Heat",
        "scores": [
            {"name": "Boston Celtics", "score": "112"},
            {"name": "Miami Heat", "score": "108"},
        ],
    },
    {
        "id": "in-progress-1",
        "sport_key": "basketball_nba",
        "commence_time": "2026-04-26T20:00:00Z",
        "completed": False,
        "home_team": "Lakers",
        "away_team": "Warriors",
        "scores": [
            {"name": "Lakers", "score": "55"},
            {"name": "Warriors", "score": "60"},
        ],
    },
    {
        "id": "yesterday-1",
        "sport_key": "basketball_nba",
        "commence_time": "2026-04-25T23:00:00Z",
        "completed": True,
        "home_team": "Knicks",
        "away_team": "Nets",
        "scores": [
            {"name": "Knicks", "score": "100"},
            {"name": "Nets", "score": "98"},
        ],
    },
]


def test_results_provider_returns_only_completed_for_date(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _NBA_SCORES)
    provider = OddsApiResultsProvider(api_key="test", sport="NBA")
    results = provider.fetch_results(date(2026, 4, 26))
    assert len(results) == 1
    r = results[0]
    assert r.ext_id == "NBA-abc123"
    assert r.home_score == 112
    assert r.away_score == 108
    assert r.status == "final"
    assert r.source == "odds_api"


def test_results_provider_filters_by_date(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _NBA_SCORES)
    provider = OddsApiResultsProvider(api_key="test", sport="NBA")
    results = provider.fetch_results(date(2026, 4, 25))
    assert len(results) == 1
    assert results[0].ext_id == "NBA-yesterday-1"


def test_results_provider_skips_unscored_completed(monkeypatch):
    payload = [{
        "id": "no-scores",
        "commence_time": "2026-04-26T23:30:00Z",
        "completed": True,
        "home_team": "A", "away_team": "B",
        "scores": None,
    }]
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: payload)
    provider = OddsApiResultsProvider(api_key="test", sport="NBA")
    assert provider.fetch_results(date(2026, 4, 26)) == []


def test_results_provider_returns_empty_without_api_key(monkeypatch):
    captured = {}

    def fake(*a, **k):
        captured["called"] = True
        return _NBA_SCORES

    monkeypatch.setattr(mod, "get_json", fake)
    provider = OddsApiResultsProvider(api_key="", sport="NBA")
    assert provider.fetch_results(date(2026, 4, 26)) == []
    assert "called" not in captured


def test_results_provider_rejects_unknown_sport():
    with pytest.raises(ValueError, match="unsupported sport"):
        OddsApiResultsProvider(api_key="test", sport="Cricket")


def test_results_provider_handles_score_string_or_int(monkeypatch):
    payload = [{
        "id": "mixed",
        "commence_time": "2026-04-26T23:30:00Z",
        "completed": True,
        "home_team": "Yankees", "away_team": "Red Sox",
        "scores": [
            {"name": "Yankees", "score": 7},        # int
            {"name": "Red Sox", "score": "3"},      # str
        ],
    }]
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: payload)
    provider = OddsApiResultsProvider(api_key="test", sport="MLB")
    results = provider.fetch_results(date(2026, 4, 26))
    assert len(results) == 1
    assert results[0].home_score == 7
    assert results[0].away_score == 3


def test_tennis_results_provider_aggregates_active(monkeypatch):
    sport_list = [
        {"key": "tennis_atp_madrid_open", "group": "Tennis", "active": True},
        {"key": "tennis_wta_madrid_open", "group": "Tennis", "active": True},
        {"key": "basketball_nba", "group": "Basketball", "active": True},
    ]
    atp_completed = [{
        "id": "atp-1",
        "commence_time": "2026-04-26T13:00:00Z",
        "completed": True,
        "home_team": "Carlos Alcaraz",
        "away_team": "Jannik Sinner",
        "scores": [
            {"name": "Carlos Alcaraz", "score": "2"},
            {"name": "Jannik Sinner", "score": "1"},
        ],
    }]
    wta_completed = [{
        "id": "wta-1",
        "commence_time": "2026-04-26T15:00:00Z",
        "completed": True,
        "home_team": "Iga Swiatek",
        "away_team": "Aryna Sabalenka",
        "scores": [
            {"name": "Iga Swiatek", "score": "2"},
            {"name": "Aryna Sabalenka", "score": "0"},
        ],
    }]

    def fake(url, *, params=None, ttl=900):
        if url.endswith("/v4/sports/"):
            return sport_list
        if "tennis_atp_madrid_open" in url:
            return atp_completed
        if "tennis_wta_madrid_open" in url:
            return wta_completed
        return []

    monkeypatch.setattr(mod, "get_json", fake)
    provider = TennisOddsApiResultsProvider(api_key="test")
    results = provider.fetch_results(date(2026, 4, 26))
    assert len(results) == 2
    ext_ids = {r.ext_id for r in results}
    assert "Tennis-atp-1" in ext_ids
    assert "Tennis-wta-1" in ext_ids
