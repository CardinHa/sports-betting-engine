from datetime import date, datetime, timezone

import pytest

from sbx.core.config import get_settings
from sbx.providers.base import (
    OddsProvider,
    ScheduleProvider,
    provider_registry,
    register_default_providers,
)


def test_register_default_providers_returns_mocks_when_use_mocks_true():
    register_default_providers()
    sp = provider_registry.get("schedule", "MLB")
    op = provider_registry.get("odds", "MLB")
    assert isinstance(sp, ScheduleProvider)
    assert isinstance(op, OddsProvider)
    games = sp.fetch_schedule(date(2026, 4, 17))
    assert len(games) >= 1
    for g in games:
        assert g.sport == "MLB"
        assert g.start_time_utc.tzinfo == timezone.utc


def test_register_default_providers_returns_real_when_use_mocks_false(monkeypatch):
    monkeypatch.setenv("SBX_USE_MOCKS", "false")
    monkeypatch.setenv("SBX_ODDS_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        register_default_providers()
        from sbx.providers.mlb_statsapi import MlbStatsApiScheduleProvider
        from sbx.providers.odds_api import OddsApiProvider
        from sbx.providers.open_meteo import OpenMeteoProvider
        sp = provider_registry.get("schedule", "MLB")
        op = provider_registry.get("odds", "MLB")
        wp = provider_registry.get("weather", "MLB")
        rp = provider_registry.get("results", "MLB")
        assert isinstance(sp, MlbStatsApiScheduleProvider)
        assert isinstance(op, OddsApiProvider)
        assert isinstance(wp, OpenMeteoProvider)
        assert hasattr(rp, "fetch_results")
        assert op.api_key == "test-key"

        # Multi-sport data collection — schedule + odds for in-season sports.
        from sbx.providers.odds_api import (
            OddsApiScheduleProvider,
            TennisOddsApiProvider,
        )
        for sport in ("NBA", "UFC"):
            assert isinstance(provider_registry.get("schedule", sport), OddsApiScheduleProvider)
            assert isinstance(provider_registry.get("odds", sport), OddsApiProvider)
        tennis_sched = provider_registry.get("schedule", "Tennis")
        tennis_odds = provider_registry.get("odds", "Tennis")
        assert isinstance(tennis_sched, TennisOddsApiProvider)
        assert tennis_sched is tennis_odds  # Same provider serves both roles.
    finally:
        get_settings.cache_clear()
