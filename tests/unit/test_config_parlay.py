import os
from sbx.core.config import Settings


def test_parlay_settings_defaults():
    s = Settings()
    assert s.parlay_unit_factor == 0.5
    assert s.parlay_min_joint_ev == 0.10
    assert s.parlay_max_pairwise_corr == 0.35
    assert s.parlay_min_joint_prob == 0.10
    assert s.parlay_max_model_market_gap == 0.30


def test_parlay_settings_env_override(monkeypatch):
    monkeypatch.setenv("SBX_PARLAY_UNIT_FACTOR", "0.4")
    monkeypatch.setenv("SBX_PARLAY_MIN_JOINT_EV", "0.02")
    monkeypatch.setenv("SBX_PARLAY_MAX_PAIRWISE_CORR", "0.25")
    monkeypatch.setenv("SBX_PARLAY_MAX_MODEL_MARKET_GAP", "0.20")
    s = Settings()
    assert s.parlay_unit_factor == 0.4
    assert s.parlay_min_joint_ev == 0.02
    assert s.parlay_max_pairwise_corr == 0.25
    assert s.parlay_max_model_market_gap == 0.20
