from datetime import date

from sbx.providers.mock.mock_results import MockResultsProvider


def test_mock_results_returns_five_games():
    prov = MockResultsProvider()
    results = prov.fetch_results(date(2026, 4, 17))
    assert len(results) == 5
    for r in results:
        assert r.status == "final"
        assert 0 <= r.home_score <= 15
        assert 0 <= r.away_score <= 15
        assert r.source == "mock"


def test_mock_results_deterministic():
    prov = MockResultsProvider()
    r1 = prov.fetch_results(date(2026, 4, 17))
    r2 = prov.fetch_results(date(2026, 4, 17))
    for a, b in zip(r1, r2, strict=False):
        assert a.home_score == b.home_score
        assert a.away_score == b.away_score
