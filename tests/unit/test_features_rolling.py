import numpy as np
import pytest

from sbx.features.rolling import ewma, rolling_rate


def test_ewma_basic():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = ewma(data, span=3)
    assert len(result) == 5
    assert result[-1] > result[0]


def test_ewma_empty():
    assert ewma([], span=3) == []


def test_rolling_rate_binary():
    hits = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    rate = rolling_rate(hits, window=5)
    assert len(rate) == 10
    assert rate[4] == pytest.approx(3 / 5)  # [1,0,1,1,0] -> 3 hits in 5
    assert rate[9] == pytest.approx(4 / 5)  # [1,0,1,1,1] -> 4 hits in 5


def test_rolling_rate_short_series():
    rate = rolling_rate([1, 0], window=5)
    assert rate[0] == pytest.approx(1 / 1)
    assert rate[1] == pytest.approx(1 / 2)
