from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from sbx.providers import odds_api as mod
from sbx.providers.odds_api import (
    OddsApiProvider,
    OddsApiScheduleProvider,
    TennisOddsApiProvider,
)
from sbx.schemas import GameDTO


_NBA_EVENTS = [
    {
        "id": "abc123",
        "commence_time": "2026-04-26T23:30:00Z",
        "home_team": "Boston Celtics",
        "away_team": "Miami Heat",
        "bookmakers": [{
            "key": "draftkings",
            "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Boston Celtics", "price": -180},
                    {"name": "Miami Heat", "price": +160},
                ]},
                {"key": "spreads", "outcomes": [
                    {"name": "Boston Celtics", "price": -110, "point": -4.5},
                    {"name": "Miami Heat", "price": -110, "point": +4.5},
                ]},
                {"key": "totals", "outcomes": [
                    {"name": "Over", "price": -110, "point": 215.5},
                    {"name": "Under", "price": -110, "point": 215.5},
                ]},
            ],
        }],
    },
]


_UFC_EVENTS = [
    {
        "id": "ufc-fight-1",
        "commence_time": "2026-04-26T22:00:00Z",
        "home_team": "Israel Adesanya",
        "away_team": "Sean Strickland",
        "bookmakers": [{
            "key": "fanduel",
            "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Israel Adesanya", "price": -250},
                    {"name": "Sean Strickland", "price": +210},
                ]},
            ],
        }],
    },
]


def test_odds_api_schedule_provider_derives_games_for_date(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _NBA_EVENTS)
    provider = OddsApiScheduleProvider(api_key="test", sport="NBA")
    games = provider.fetch_schedule(date(2026, 4, 26))
    assert len(games) == 1
    g = games[0]
    assert g.sport == "NBA"
    assert g.home_team == "Boston Celtics"
    assert g.away_team == "Miami Heat"
    assert g.ext_id == "NBA-abc123"


def test_odds_api_schedule_provider_filters_other_dates(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _NBA_EVENTS)
    provider = OddsApiScheduleProvider(api_key="test", sport="NBA")
    # Event is on 2026-04-26 UTC; ask for a different day.
    games = provider.fetch_schedule(date(2026, 4, 25))
    assert games == []


def test_odds_api_schedule_provider_returns_empty_without_api_key(monkeypatch):
    captured = {}

    def fake_get_json(*a, **k):
        captured["called"] = True
        return _NBA_EVENTS

    monkeypatch.setattr(mod, "get_json", fake_get_json)
    provider = OddsApiScheduleProvider(api_key="", sport="NBA")
    games = provider.fetch_schedule(date(2026, 4, 26))
    assert games == []
    assert "called" not in captured


def test_odds_api_provider_uses_spread_for_nba(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _NBA_EVENTS)
    provider = OddsApiProvider(api_key="test", sport="NBA")
    # Provide a matching game so the provider can resolve quotes.
    game = OddsApiScheduleProvider(api_key="test", sport="NBA").fetch_schedule(date(2026, 4, 26))[0]
    quotes = provider.fetch_odds([game])
    all_quotes = quotes[game.ext_id]
    markets = {q.market for q in all_quotes}
    assert "moneyline" in markets
    assert "spread" in markets       # NBA: spreads → "spread", not "runline"
    assert "total" in markets
    assert "runline" not in markets


def test_odds_api_provider_uses_runline_for_mlb(monkeypatch):
    mlb_event = {
        "id": "xyz",
        "commence_time": "2026-04-26T17:05:00Z",
        "home_team": "New York Yankees",
        "away_team": "Boston Red Sox",
        "bookmakers": [{
            "key": "draftkings",
            "markets": [{"key": "spreads", "outcomes": [
                {"name": "New York Yankees", "price": -110, "point": -1.5},
                {"name": "Boston Red Sox", "price": -110, "point": +1.5},
            ]}],
        }],
    }
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: [mlb_event])
    provider = OddsApiProvider(api_key="test", sport="MLB")
    game = OddsApiScheduleProvider(api_key="test", sport="MLB").fetch_schedule(date(2026, 4, 26))[0]
    quotes = provider.fetch_odds([game])
    markets = {q.market for q in quotes[game.ext_id]}
    assert "runline" in markets
    assert "spread" not in markets


def test_odds_api_provider_ufc_h2h_only(monkeypatch):
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: _UFC_EVENTS)
    provider = OddsApiProvider(api_key="test", sport="UFC")
    game = OddsApiScheduleProvider(api_key="test", sport="UFC").fetch_schedule(date(2026, 4, 26))[0]
    quotes = provider.fetch_odds([game])
    fight_quotes = quotes[game.ext_id]
    assert all(q.market == "moneyline" for q in fight_quotes)
    assert {q.side for q in fight_quotes} == {"home", "away"}


def _mlb_statsapi_game(ext_id: str, home_abbr: str, away_abbr: str, start: datetime) -> GameDTO:
    """Build a GameDTO shaped like one sourced from MLB StatsAPI: abbreviation
    home/away team codes and an ext_id independent of any OddsAPI event id."""
    return GameDTO(
        sport="MLB", ext_id=ext_id, home_team=home_abbr, away_team=away_abbr,
        start_time_utc=start, status="scheduled", venue=None, source="mlb_statsapi",
    )


def test_odds_api_mlb_matches_nyy_vs_nym_by_full_name(monkeypatch):
    # Same-city matchup: NYY and NYM both start with "NY", the old 3-char
    # prefix logic risked cross-assigning them. Schedule (StatsAPI) is
    # abbreviation-keyed; odds (OddsAPI) uses full names and its own event id
    # scheme, so this only resolves via the explicit team-name mapping.
    start = datetime(2026, 6, 15, 23, 10, tzinfo=timezone.utc)
    nyy_event = {
        "id": "oddsapi-evt-1",
        "commence_time": "2026-06-15T23:10:00Z",
        "home_team": "New York Yankees",
        "away_team": "Boston Red Sox",
        "bookmakers": [{"key": "draftkings", "markets": [{"key": "h2h", "outcomes": [
            {"name": "New York Yankees", "price": -150},
            {"name": "Boston Red Sox", "price": +130},
        ]}]}],
    }
    nym_event = {
        "id": "oddsapi-evt-2",
        "commence_time": "2026-06-15T23:10:00Z",
        "home_team": "New York Mets",
        "away_team": "Atlanta Braves",
        "bookmakers": [{"key": "draftkings", "markets": [{"key": "h2h", "outcomes": [
            {"name": "New York Mets", "price": -120},
            {"name": "Atlanta Braves", "price": +100},
        ]}]}],
    }
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: [nyy_event, nym_event])

    provider = OddsApiProvider(api_key="test", sport="MLB")
    nyy_game = _mlb_statsapi_game("MLB-1001", "NYY", "BOS", start)
    nym_game = _mlb_statsapi_game("MLB-1002", "NYM", "ATL", start)
    quotes = provider.fetch_odds([nyy_game, nym_game])

    nyy_ml = {q.side: q.price_american for q in quotes[nyy_game.ext_id] if q.market == "moneyline"}
    nym_ml = {q.side: q.price_american for q in quotes[nym_game.ext_id] if q.market == "moneyline"}
    assert nyy_ml == {"home": -150, "away": 130}
    assert nym_ml == {"home": -120, "away": 100}


def test_odds_api_mlb_matches_lad_vs_laa_by_full_name(monkeypatch):
    # Same-city matchup: LAD and LAA both start with "LA".
    start = datetime(2026, 6, 20, 2, 10, tzinfo=timezone.utc)
    lad_event = {
        "id": "oddsapi-evt-3",
        "commence_time": "2026-06-20T02:10:00Z",
        "home_team": "Los Angeles Dodgers",
        "away_team": "San Francisco Giants",
        "bookmakers": [{"key": "draftkings", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Los Angeles Dodgers", "price": -200},
            {"name": "San Francisco Giants", "price": +170},
        ]}]}],
    }
    laa_event = {
        "id": "oddsapi-evt-4",
        "commence_time": "2026-06-20T02:10:00Z",
        "home_team": "Los Angeles Angels",
        "away_team": "Seattle Mariners",
        "bookmakers": [{"key": "draftkings", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Los Angeles Angels", "price": +110},
            {"name": "Seattle Mariners", "price": -130},
        ]}]}],
    }
    monkeypatch.setattr(mod, "get_json", lambda *a, **k: [lad_event, laa_event])

    provider = OddsApiProvider(api_key="test", sport="MLB")
    lad_game = _mlb_statsapi_game("MLB-2001", "LAD", "SFG", start)
    laa_game = _mlb_statsapi_game("MLB-2002", "LAA", "SEA", start)
    quotes = provider.fetch_odds([lad_game, laa_game])

    lad_ml = {q.side: q.price_american for q in quotes[lad_game.ext_id] if q.market == "moneyline"}
    laa_ml = {q.side: q.price_american for q in quotes[laa_game.ext_id] if q.market == "moneyline"}
    assert lad_ml == {"home": -200, "away": 170}
    assert laa_ml == {"home": 110, "away": -130}


def test_odds_api_classify_side_same_city_names_do_not_cross_assign():
    # Direct check on the side-classification helper: an away team whose
    # full name shares a prefix with the home team's must not be classified
    # as "home" (the old `name.startswith(home[:3])` logic would do this
    # for e.g. "New York Yankees" / "New York Mets").
    assert mod._classify_side("New York Yankees", "New York Yankees", "New York Mets") == "home"
    assert mod._classify_side("New York Mets", "New York Yankees", "New York Mets") == "away"
    assert mod._classify_side("Someone Else", "New York Yankees", "New York Mets") is None


def test_odds_api_provider_rejects_unknown_sport():
    with pytest.raises(ValueError, match="unsupported sport"):
        OddsApiProvider(api_key="test", sport="Cricket")


def test_tennis_provider_aggregates_active_tournaments(monkeypatch):
    sport_list = [
        {"key": "tennis_atp_madrid_open", "group": "Tennis", "active": True},
        {"key": "tennis_wta_madrid_open", "group": "Tennis", "active": True},
        {"key": "tennis_atp_french_open", "group": "Tennis", "active": False},
        {"key": "basketball_nba", "group": "Basketball", "active": True},
    ]
    atp_event = {
        "id": "atp-madrid-1",
        "commence_time": "2026-04-26T13:00:00Z",
        "home_team": "Carlos Alcaraz",
        "away_team": "Jannik Sinner",
        "bookmakers": [{"key": "betmgm", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Carlos Alcaraz", "price": -150},
            {"name": "Jannik Sinner", "price": +130},
        ]}]}],
    }
    wta_event = {
        "id": "wta-madrid-1",
        "commence_time": "2026-04-26T15:00:00Z",
        "home_team": "Iga Swiatek",
        "away_team": "Aryna Sabalenka",
        "bookmakers": [{"key": "betmgm", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Iga Swiatek", "price": -140},
            {"name": "Aryna Sabalenka", "price": +120},
        ]}]}],
    }

    def fake_get_json(url, *, params=None, ttl=900):
        if url.endswith("/v4/sports/"):
            return sport_list
        if "tennis_atp_madrid_open" in url:
            return [atp_event]
        if "tennis_wta_madrid_open" in url:
            return [wta_event]
        if "tennis_atp_french_open" in url:
            return []
        return []

    monkeypatch.setattr(mod, "get_json", fake_get_json)
    provider = TennisOddsApiProvider(api_key="test")
    games = provider.fetch_schedule(date(2026, 4, 26))
    assert len(games) == 2
    names = {g.home_team for g in games}
    assert "Carlos Alcaraz" in names
    assert "Iga Swiatek" in names

    quotes = provider.fetch_odds(games)
    assert len(quotes) == 2
    assert all(any(q.market == "moneyline" for q in qs) for qs in quotes.values())
