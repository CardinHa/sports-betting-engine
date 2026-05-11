"""Tests for the feature-flip logic that ensures balanced training labels.

UFCStats always lists the winner as fighter_a, so without flipping,
all training labels would be 1.  _flip_features + bout_id % 2 gives ~50/50.
"""
from sbx.train.ufc_train import _flip_features


_SAMPLE = {
    "reach_diff": 3.0,
    "height_diff": -1.0,
    "a_reach": 74.0,
    "b_reach": 71.0,
    "stance_oa": 1.0,
    "a_age": 28.5,
    "b_age": 32.0,
    "a_win_rate_5": 0.8,
    "b_win_rate_5": 0.4,
    "a_ko_rate_5": 0.4,
    "b_ko_rate_5": 0.2,
    "a_sub_rate_5": 0.2,
    "b_sub_rate_5": 0.0,
    "a_kd_avg_5": 0.6,
    "b_kd_avg_5": 0.0,
    "a_finishes_conceded_5": 0.2,
    "b_finishes_conceded_5": 0.4,
    "a_sig_acc_5": 0.55,
    "b_sig_acc_5": 0.45,
    "a_td_acc_5": 0.5,
    "b_td_acc_5": 0.3,
    "a_td_def_5": 0.7,
    "b_td_def_5": 0.6,
    "a_ctrl_avg_5": 60.0,
    "b_ctrl_avg_5": 20.0,
    "a_win_streak": 3.0,
    "b_win_streak": 1.0,
    "a_loss_streak": 0.0,
    "b_loss_streak": 2.0,
    "a_days_rest": 120.0,
    "b_days_rest": 90.0,
    "experience_diff": 5.0,
    "is_title_fight": 1.0,
    "is_5round": 1.0,
}


def test_flip_swaps_a_and_b_features():
    flipped = _flip_features(_SAMPLE)
    assert flipped["a_win_rate_5"] == _SAMPLE["b_win_rate_5"]
    assert flipped["b_win_rate_5"] == _SAMPLE["a_win_rate_5"]
    assert flipped["a_reach"] == _SAMPLE["b_reach"]
    assert flipped["b_reach"] == _SAMPLE["a_reach"]
    assert flipped["a_age"] == _SAMPLE["b_age"]
    assert flipped["b_age"] == _SAMPLE["a_age"]


def test_flip_negates_diff_features():
    flipped = _flip_features(_SAMPLE)
    assert flipped["reach_diff"] == -_SAMPLE["reach_diff"]
    assert flipped["height_diff"] == -_SAMPLE["height_diff"]
    assert flipped["experience_diff"] == -_SAMPLE["experience_diff"]


def test_flip_preserves_symmetric_features():
    flipped = _flip_features(_SAMPLE)
    assert flipped["stance_oa"] == _SAMPLE["stance_oa"]
    assert flipped["is_title_fight"] == _SAMPLE["is_title_fight"]
    assert flipped["is_5round"] == _SAMPLE["is_5round"]


def test_flip_is_involution():
    """Flipping twice should return the original."""
    double_flipped = _flip_features(_flip_features(_SAMPLE))
    for key in _SAMPLE:
        assert abs(double_flipped[key] - _SAMPLE[key]) < 1e-9, f"Mismatch at {key}"


def test_flip_preserves_all_keys():
    flipped = _flip_features(_SAMPLE)
    assert set(flipped.keys()) == set(_SAMPLE.keys())


def test_flip_ko_and_sub_rates():
    flipped = _flip_features(_SAMPLE)
    assert flipped["a_ko_rate_5"] == _SAMPLE["b_ko_rate_5"]
    assert flipped["b_ko_rate_5"] == _SAMPLE["a_ko_rate_5"]
    assert flipped["a_kd_avg_5"] == _SAMPLE["b_kd_avg_5"]
    assert flipped["b_kd_avg_5"] == _SAMPLE["a_kd_avg_5"]
