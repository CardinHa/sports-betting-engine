
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sbx.edge.odds import (
    american_to_decimal,
    american_to_implied,
    decimal_to_american,
    decimal_to_implied,
    devig_shin,
    devig_two_way,
)


def test_american_to_decimal_known_values():
    assert american_to_decimal(+100) == pytest.approx(2.0)
    assert american_to_decimal(-110) == pytest.approx(1.9090909, rel=1e-4)
    assert american_to_decimal(+150) == pytest.approx(2.5)


def test_decimal_to_american_round_trip():
    for a in (-250, -110, +100, +135, +300):
        assert decimal_to_american(american_to_decimal(a)) == a


def test_implied_probability_sums_exceed_one_for_vig():
    p_home = american_to_implied(-150)
    p_away = american_to_implied(+130)
    assert p_home + p_away > 1.0


def test_devig_two_way_normalizes_to_one():
    ph, pa = devig_two_way(american_to_implied(-150), american_to_implied(+130))
    assert ph + pa == pytest.approx(1.0, abs=1e-9)
    assert ph > pa  # favorite stays favorite


@given(st.integers(min_value=-10000, max_value=-101) | st.integers(min_value=100, max_value=10000))
def test_implied_in_unit_interval(a):
    p = american_to_implied(a)
    assert 0.0 < p < 1.0


def test_devig_shin_normalizes_to_one():
    ph, pa = devig_shin(american_to_implied(-150), american_to_implied(+130))
    assert ph + pa == pytest.approx(1.0, abs=1e-9)
    assert ph > pa


def test_devig_shin_symmetric_matches_multiplicative():
    # For symmetric -110/-110, Shin and multiplicative converge.
    ph_s, pa_s = devig_shin(american_to_implied(-110), american_to_implied(-110))
    ph_m, pa_m = devig_two_way(american_to_implied(-110), american_to_implied(-110))
    assert ph_s == pytest.approx(ph_m, abs=0.005)


def test_devig_shin_asymmetric_differs_from_multiplicative():
    # On a heavily skewed line, Shin gives a different split than multiplicative.
    ph_s, _ = devig_shin(american_to_implied(-250), american_to_implied(+200))
    ph_m, _ = devig_two_way(american_to_implied(-250), american_to_implied(+200))
    assert abs(ph_s - ph_m) > 0.005


def test_decimal_to_implied_inverse():
    assert decimal_to_implied(2.0) == pytest.approx(0.5)
    assert decimal_to_implied(1.5) == pytest.approx(1 / 1.5)


def test_devig_shin_favorite_prob_at_least_multiplicative():
    # Shin's model attributes more of the overround to the favorite than
    # proportional (multiplicative) devigging does, so the favorite's Shin
    # fair probability should be >= its multiplicative fair probability.
    ph_s, _ = devig_shin(american_to_implied(-250), american_to_implied(+200))
    ph_m, _ = devig_two_way(american_to_implied(-250), american_to_implied(+200))
    assert ph_s >= ph_m


def test_devig_shin_known_values_minus250_plus200():
    # Regression check against the reference Shin (1993) calculation for
    # -250/+200: fair favorite prob ~0.690, fair underdog prob ~0.310.
    ph, pa = devig_shin(american_to_implied(-250), american_to_implied(+200))
    assert ph == pytest.approx(0.690, abs=0.001)
    assert pa == pytest.approx(0.310, abs=0.001)
