from datetime import datetime, timezone

from sbx.core.clock import FrozenClock, SystemClock


def test_system_clock_returns_utc():
    c = SystemClock()
    now = c.now()
    assert now.tzinfo == timezone.utc


def test_frozen_clock_naive_gets_utc():
    c = FrozenClock(datetime(2026, 4, 16, 18, 0, 0))
    assert c.now().tzinfo == timezone.utc
    assert c.now().year == 2026


def test_frozen_clock_aware_preserved():
    d = datetime(2026, 4, 16, 18, 0, 0, tzinfo=timezone.utc)
    assert FrozenClock(d).now() == d
