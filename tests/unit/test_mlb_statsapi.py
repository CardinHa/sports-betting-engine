from __future__ import annotations

from datetime import date

import pytest

from sbx.providers import mlb_statsapi as mod


_HYDRATED_SCHEDULE = {
    "dates": [{
        "games": [
            {
                "gamePk": 745001,
                "gameDate": "2026-04-25T17:05:00Z",
                "status": {"abstractGameState": "Final", "detailedState": "Final"},
                "venue": {"name": "Yankee Stadium"},
                "teams": {
                    "home": {"team": {"abbreviation": "NYY", "name": "New York Yankees"}},
                    "away": {"team": {"abbreviation": "BOS", "name": "Boston Red Sox"}},
                },
            },
            {
                "gamePk": 745002,
                "gameDate": "2026-04-25T20:10:00Z",
                "status": {"abstractGameState": "Live", "detailedState": "In Progress"},
                "venue": {"name": "Fenway Park"},
                "teams": {
                    "home": {"team": {"abbreviation": "BOS", "name": "Boston Red Sox"}},
                    "away": {"team": {"abbreviation": "NYY", "name": "New York Yankees"}},
                },
            },
        ]
    }]
}


_HYDRATED_RESULTS = {
    "dates": [{
        "games": [
            {
                "gamePk": 745001,
                "status": {"abstractGameState": "Final", "detailedState": "Final"},
                "teams": {
                    "home": {"team": {"abbreviation": "NYY"}},
                    "away": {"team": {"abbreviation": "BOS"}},
                },
                "linescore": {
                    "teams": {
                        "home": {"runs": 5, "hits": 8, "errors": 0},
                        "away": {"runs": 3, "hits": 6, "errors": 1},
                    },
                },
            },
            {
                "gamePk": 745002,
                "status": {"abstractGameState": "Live", "detailedState": "In Progress"},
                "teams": {
                    "home": {"team": {"abbreviation": "BOS"}},
                    "away": {"team": {"abbreviation": "NYY"}},
                },
                "linescore": {
                    "teams": {
                        "home": {"runs": 2},
                        "away": {"runs": 1},
                    },
                },
            },
            {
                "gamePk": 745003,
                "status": {"abstractGameState": "Final", "detailedState": "Postponed"},
                "teams": {
                    "home": {"team": {"abbreviation": "PHI"}},
                    "away": {"team": {"abbreviation": "WSH"}},
                },
            },
        ]
    }]
}


def test_schedule_provider_requests_team_hydration(monkeypatch):
    captured: dict = {}

    def fake_get_json(url, *, params=None, ttl=900):
        captured["params"] = params
        return _HYDRATED_SCHEDULE

    monkeypatch.setattr(mod, "get_json", fake_get_json)
    provider = mod.MlbStatsApiScheduleProvider()
    games = provider.fetch_schedule(date(2026, 4, 25))
    assert "team" in captured["params"].get("hydrate", "")
    assert len(games) == 2
    assert games[0].home_team == "NYY"
    assert games[0].away_team == "BOS"
    assert games[0].ext_id == "MLB-745001"
    assert games[0].venue == "Yankee Stadium"


def test_schedule_provider_does_not_silently_drop_games(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _HYDRATED_SCHEDULE)
    provider = mod.MlbStatsApiScheduleProvider()
    games = provider.fetch_schedule(date(2026, 4, 25))
    assert len(games) == 2


def test_results_provider_skips_in_progress_games(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _HYDRATED_RESULTS)
    provider = mod.MlbStatsApiResultsProvider()
    results = provider.fetch_results(date(2026, 4, 25))
    by_id = {r.ext_id: r for r in results}
    assert "MLB-745002" not in by_id
    assert by_id["MLB-745001"].home_score == 5
    assert by_id["MLB-745001"].away_score == 3
    assert by_id["MLB-745001"].status == "final"
    assert by_id["MLB-745001"].source == "mlb_statsapi"


def test_results_provider_requests_linescore_hydration(monkeypatch):
    captured: dict = {}

    def fake_get_json(url, *, params=None, ttl=900):
        captured["params"] = params
        return _HYDRATED_RESULTS

    monkeypatch.setattr(mod, "get_json", fake_get_json)
    mod.MlbStatsApiResultsProvider().fetch_results(date(2026, 4, 25))
    assert "linescore" in captured["params"].get("hydrate", "")


def test_results_provider_handles_postponed_as_status(monkeypatch):
    postponed_only = {"dates": [{"games": [{
        "gamePk": 999,
        "status": {"abstractGameState": "Final", "detailedState": "Postponed"},
        "teams": {
            "home": {"team": {"abbreviation": "NYY"}},
            "away": {"team": {"abbreviation": "BOS"}},
        },
    }]}]}
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: postponed_only)
    results = mod.MlbStatsApiResultsProvider().fetch_results(date(2026, 4, 25))
    assert len(results) == 1
    assert results[0].status == "postponed"
