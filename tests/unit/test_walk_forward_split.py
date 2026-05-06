"""Unit tests for walk_forward_split — Phase 3 of Wave 2 LightGBM plan.

Asserts:
- No future leakage: every game in the validation/test window is strictly
  after every game in the training window.
- Disjoint game_id sets across folds.
- Correct proportions (60/20/20 ± a small tolerance for uneven sizes).
- At least 10 games required to produce a valid split.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sbx.train.walk_forward import walk_forward_split, TrainingDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rows(n: int, start_year: int = 2024) -> list[dict]:
    """Generate n synthetic game rows sorted chronologically."""
    base = datetime(start_year, 4, 1, 18, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        rows.append({
            "game_id": i + 1,
            "start_time_utc": base + timedelta(days=i),
            "home_win": i % 2,
            "total_runs": 7.0 + (i % 5),
            "features": {
                "home_sp_era": 3.5 + (i % 10) * 0.1,
                "away_sp_era": 4.0,
                "home_lineup_woba": 0.320,
                "away_lineup_woba": 0.310,
            },
        })
    return rows


# ---------------------------------------------------------------------------
# Split correctness
# ---------------------------------------------------------------------------


def test_walk_forward_split_no_future_leakage():
    """The latest training date must be strictly before the earliest val date."""
    rows = _make_rows(100)
    ds = walk_forward_split(rows)

    train_max = max(r["start_time_utc"] for r in ds.train_rows)
    val_min = min(r["start_time_utc"] for r in ds.val_rows)
    test_min = min(r["start_time_utc"] for r in ds.test_rows)

    assert train_max < val_min, f"Leakage: train_max={train_max} >= val_min={val_min}"
    assert val_min < test_min or ds.val_rows[-1]["start_time_utc"] < test_min


def test_walk_forward_split_disjoint_game_ids():
    rows = _make_rows(100)
    ds = walk_forward_split(rows)

    train_ids = {r["game_id"] for r in ds.train_rows}
    val_ids = {r["game_id"] for r in ds.val_rows}
    test_ids = {r["game_id"] for r in ds.test_rows}

    assert not (train_ids & val_ids), "Train and val share game IDs"
    assert not (train_ids & test_ids), "Train and test share game IDs"
    assert not (val_ids & test_ids), "Val and test share game IDs"
    assert train_ids | val_ids | test_ids == {r["game_id"] for r in rows}


def test_walk_forward_split_proportions():
    rows = _make_rows(100)
    ds = walk_forward_split(rows)

    n = len(rows)
    # Allow ±3 games slack due to integer rounding
    assert abs(len(ds.train_rows) - int(n * 0.6)) <= 3
    assert abs(len(ds.val_rows) - int(n * 0.2)) <= 3
    assert abs(len(ds.test_rows) - int(n * 0.2)) <= 3


def test_walk_forward_split_train_end_before_val_start():
    rows = _make_rows(50)
    ds = walk_forward_split(rows)
    assert ds.train_end_date < ds.val_start_date, (
        f"train_end_date={ds.train_end_date} must be < val_start_date={ds.val_start_date}"
    )
    assert ds.val_end_date < ds.test_start_date


def test_walk_forward_split_requires_minimum_rows():
    with pytest.raises(ValueError, match="at least"):
        walk_forward_split(_make_rows(5))


def test_walk_forward_split_sorted_input():
    """Unsorted input should still produce a correct chronological split."""
    import random
    rows = _make_rows(60)
    shuffled = rows.copy()
    random.shuffle(shuffled)
    ds = walk_forward_split(shuffled)

    train_max = max(r["start_time_utc"] for r in ds.train_rows)
    val_min = min(r["start_time_utc"] for r in ds.val_rows)
    assert train_max < val_min


def test_training_dataset_has_expected_fields():
    rows = _make_rows(30)
    ds = walk_forward_split(rows)
    assert isinstance(ds, TrainingDataset)
    assert ds.train_rows
    assert ds.val_rows
    assert ds.test_rows
    assert ds.train_end_date is not None
    assert ds.val_start_date is not None
    assert ds.val_end_date is not None
    assert ds.test_start_date is not None
