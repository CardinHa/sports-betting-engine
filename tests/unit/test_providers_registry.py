from datetime import date, datetime, timezone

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
