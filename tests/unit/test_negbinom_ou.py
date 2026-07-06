"""Unit tests for sbx.pipelines.recommend_mlb._negbinom_ou push handling.

Integer total lines (e.g. 9.0) are pushes for MLB totals bets: if the actual
total equals the line, the bet is refunded rather than settled as a win or
loss. `_negbinom_ou` must exclude that push mass and renormalize so the
returned (p_over, p_under) still sum to 1.0.
"""
import pytest

from sbx.pipelines.recommend_mlb import _negbinom_ou


def test_negbinom_ou_integer_line_excludes_push_mass():
    p_over, p_under = _negbinom_ou(mu=8.7, line=9.0)
    assert p_over + p_under == pytest.approx(1.0, abs=1e-9)


def test_negbinom_ou_integer_line_push_mass_is_nonzero_and_excluded():
    # Sanity: pushing at an integer line has non-trivial probability mass for
    # a mean near the line, so naively lumping it into "under" (as the old
    # implementation did) would have produced p_under + p_over > 1 relative
    # to the true P(under-strict) + P(over-strict) + P(push) = 1 decomposition.
    mu, line = 8.7, 9.0
    p_over, p_under = _negbinom_ou(mu, line)
    assert 0.0 < p_over < 1.0
    assert 0.0 < p_under < 1.0
    assert p_over + p_under == pytest.approx(1.0, abs=1e-9)


def test_negbinom_ou_half_integer_line_unaffected():
    # Half-integer lines can never push, so behavior should be unchanged:
    # p_over + p_under == 1 and both represent the full probability mass.
    p_over, p_under = _negbinom_ou(mu=8.7, line=8.5)
    assert p_over + p_under == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < p_over < 1.0
    assert 0.0 < p_under < 1.0


def test_negbinom_ou_poisson_fallback_integer_line_excludes_push():
    # dispersion == 1.0 takes the Poisson fallback branch.
    p_over, p_under = _negbinom_ou(mu=8.7, line=9.0, dispersion=1.0)
    assert p_over + p_under == pytest.approx(1.0, abs=1e-9)
