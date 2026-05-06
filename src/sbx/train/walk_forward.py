"""Walk-forward training for MLB moneyline and totals models.

Data flow:
    1. load_training_data() — pull Feature + ActualResult rows from DB
    2. walk_forward_split()  — chronological 60/20/20 split, no random k-fold
    3. train_lgbm()          — LightGBM binary (moneyline) + regressor (totals)
    4. save_artifact()       — pkl + metadata.json under models/<version>/

No future leakage guarantee: every feature is computed as-of game start time
(enforced by the backfill pipeline). The split preserves chronological order
so the model is never evaluated on data it could have seen during training.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Feature, Game

log = get_logger(__name__)

_MIN_ROWS = 10  # minimum games to produce a valid split
_MODELS_DIR = Path("models")

# Ordered list of feature keys extracted from the DB.
# Features absent for a game are filled with the column median.
_FEATURE_KEYS = [
    "home_sp_era", "home_sp_fip", "home_sp_k9", "home_sp_bb9", "home_sp_ip",
    "home_bp_era", "home_bp_fip",
    "home_lineup_woba", "home_lineup_iso", "home_lineup_k_pct",
    "away_sp_era", "away_sp_fip", "away_sp_k9", "away_sp_bb9", "away_sp_ip",
    "away_bp_era", "away_bp_fip",
    "away_lineup_woba", "away_lineup_iso", "away_lineup_k_pct",
    "temp_f", "wind_mph", "wind_dir", "precip_prob", "humidity", "is_night",
]


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------

@dataclass
class TrainingDataset:
    train_rows: list[dict]
    val_rows: list[dict]
    test_rows: list[dict]
    train_end_date: date
    val_start_date: date
    val_end_date: date
    test_start_date: date


@dataclass
class TrainResult:
    model_version: str
    moneyline_artifact: Path | None = None
    totals_artifact: Path | None = None
    moneyline_metrics: dict = field(default_factory=dict)
    totals_metrics: dict = field(default_factory=dict)
    promoted: bool = False
    promotion_failures: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_training_data(date_from: date, date_to: date) -> list[dict]:
    """Load Feature + ActualResult rows joined to Game for a date range."""
    from sqlalchemy import select

    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc)

    rows: list[dict] = []
    with session_scope() as s:
        games = s.execute(
            select(Game, ActualResult)
            .join(ActualResult, Game.id == ActualResult.game_id)
            .where(Game.sport == "MLB")
            .where(Game.start_time_utc >= start)
            .where(Game.start_time_utc <= end)
            .where(ActualResult.status == "final")
            .order_by(Game.start_time_utc)
        ).all()

        for game, result in games:
            feat_rows = s.execute(
                select(Feature).where(Feature.game_id == game.id)
            ).scalars().all()
            if not feat_rows:
                continue
            feat_map = {f.feature_key: f.feature_value for f in feat_rows}
            rows.append({
                "game_id": game.id,
                "start_time_utc": game.start_time_utc,
                "home_score": result.home_score,
                "away_score": result.away_score,
                "home_win": 1 if (result.home_score or 0) > (result.away_score or 0) else 0,
                "total_runs": float((result.home_score or 0) + (result.away_score or 0)),
                "features": feat_map,
            })

    log.info("training_data_loaded", rows=len(rows), from_date=date_from.isoformat(), to_date=date_to.isoformat())
    return rows


# ---------------------------------------------------------------------------
# Walk-forward split
# ---------------------------------------------------------------------------

def walk_forward_split(rows: list[dict], train_pct: float = 0.60, val_pct: float = 0.20) -> TrainingDataset:
    """Split rows chronologically into train / val / test with no future leakage.

    Rows are sorted by start_time_utc. Cutpoints are integer indices so every
    game appears in exactly one split.
    """
    if len(rows) < _MIN_ROWS:
        raise ValueError(f"walk_forward_split requires at least {_MIN_ROWS} rows, got {len(rows)}")

    sorted_rows = sorted(rows, key=lambda r: r["start_time_utc"])
    n = len(sorted_rows)
    train_end = int(n * train_pct)
    val_end = train_end + int(n * val_pct)

    train_rows = sorted_rows[:train_end]
    val_rows = sorted_rows[train_end:val_end]
    test_rows = sorted_rows[val_end:]

    return TrainingDataset(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        train_end_date=train_rows[-1]["start_time_utc"].date(),
        val_start_date=val_rows[0]["start_time_utc"].date(),
        val_end_date=val_rows[-1]["start_time_utc"].date(),
        test_start_date=test_rows[0]["start_time_utc"].date(),
    )


# ---------------------------------------------------------------------------
# Feature matrix builder
# ---------------------------------------------------------------------------

def _build_matrix(rows: list[dict], feature_keys: list[str], medians: dict[str, float] | None = None) -> np.ndarray:
    """Convert row dicts to a float32 numpy matrix.

    Unknown features are filled with the column median (from training set when
    provided, else computed from the current rows).
    """
    mat = []
    for row in rows:
        feats = row.get("features", {})
        mat.append([feats.get(k, float("nan")) for k in feature_keys])
    X = np.array(mat, dtype=np.float32)

    # Fill NaN with column medians
    for col_idx, key in enumerate(feature_keys):
        col = X[:, col_idx]
        nan_mask = np.isnan(col)
        if nan_mask.any():
            if medians and key in medians:
                fill = medians[key]
            else:
                valid = col[~nan_mask]
                fill = float(np.median(valid)) if len(valid) > 0 else 0.0
            col[nan_mask] = fill
            X[:, col_idx] = col

    return X


def _compute_medians(rows: list[dict], feature_keys: list[str]) -> dict[str, float]:
    X = _build_matrix(rows, feature_keys)
    return {k: float(np.nanmedian(X[:, i])) for i, k in enumerate(feature_keys)}


# ---------------------------------------------------------------------------
# LightGBM training
# ---------------------------------------------------------------------------

def train_lgbm(ds: TrainingDataset, model_version: str) -> TrainResult:
    """Train moneyline (binary) and totals (regression) LightGBM models."""
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError("lightgbm is required for Wave 2 training: pip install lightgbm") from e

    result = TrainResult(model_version=model_version)
    medians = _compute_medians(ds.train_rows, _FEATURE_KEYS)

    X_train = _build_matrix(ds.train_rows, _FEATURE_KEYS, medians)
    X_val = _build_matrix(ds.val_rows, _FEATURE_KEYS, medians)
    X_test = _build_matrix(ds.test_rows, _FEATURE_KEYS, medians)

    y_ml_train = np.array([r["home_win"] for r in ds.train_rows], dtype=np.float32)
    y_ml_val = np.array([r["home_win"] for r in ds.val_rows], dtype=np.float32)
    y_ml_test = np.array([r["home_win"] for r in ds.test_rows], dtype=np.float32)

    y_tot_train = np.array([r["total_runs"] for r in ds.train_rows], dtype=np.float32)
    y_tot_val = np.array([r["total_runs"] for r in ds.val_rows], dtype=np.float32)
    y_tot_test = np.array([r["total_runs"] for r in ds.test_rows], dtype=np.float32)

    # --- Moneyline binary classifier ---
    log.info("lgbm_train_moneyline_start", train=len(X_train), val=len(X_val))
    ml_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "verbosity": -1,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
    }
    ml_train_ds = lgb.Dataset(X_train, label=y_ml_train, feature_name=_FEATURE_KEYS)
    ml_val_ds = lgb.Dataset(X_val, label=y_ml_val, reference=ml_train_ds)
    ml_model = lgb.train(
        ml_params,
        ml_train_ds,
        valid_sets=[ml_val_ds],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)],
    )
    ml_probas = ml_model.predict(X_test)
    ml_brier = float(np.mean((ml_probas - y_ml_test) ** 2))
    ml_std = float(np.std(ml_probas))
    result.moneyline_metrics = {
        "brier_score": round(ml_brier, 4),
        "prob_std": round(ml_std, 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "best_iteration": ml_model.best_iteration,
    }
    log.info("lgbm_moneyline_done", **result.moneyline_metrics)

    # --- Totals regressor ---
    log.info("lgbm_train_totals_start", train=len(X_train), val=len(X_val))
    tot_params = {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
    }
    tot_train_ds = lgb.Dataset(X_train, label=y_tot_train, feature_name=_FEATURE_KEYS)
    tot_val_ds = lgb.Dataset(X_val, label=y_tot_val, reference=tot_train_ds)
    tot_model = lgb.train(
        tot_params,
        tot_train_ds,
        valid_sets=[tot_val_ds],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)],
    )
    tot_preds = tot_model.predict(X_test)
    tot_rmse = float(np.sqrt(np.mean((tot_preds - y_tot_test) ** 2)))
    result.totals_metrics = {
        "rmse": round(tot_rmse, 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "best_iteration": tot_model.best_iteration,
    }
    log.info("lgbm_totals_done", **result.totals_metrics)

    # --- Calibrate moneyline probabilities ---
    from sbx.train.calibrate import IsotonicCalibrator
    from sbx.train.promotion import PromotionGate

    calibrator = IsotonicCalibrator()
    val_probas = ml_model.predict(X_val)
    calibrator.fit(val_probas, y_ml_val)
    calibrated_test = calibrator.predict(ml_probas)

    # --- Promotion gate on calibrated probabilities ---
    gate = PromotionGate()
    gate_result = gate.evaluate(calibrated_test, y_ml_test)
    result.promoted = gate_result.passed
    result.promotion_failures = gate_result.failures

    brier_cal = float(np.mean((calibrated_test - y_ml_test) ** 2))
    result.moneyline_metrics["calibrated_brier"] = round(brier_cal, 4)
    result.moneyline_metrics["calibrated_std"] = round(float(np.std(calibrated_test)), 4)

    log.info(
        "lgbm_promotion_gate",
        passed=gate_result.passed,
        brier=gate_result.metrics.get("brier_score"),
        prob_std=gate_result.metrics.get("prob_std"),
        failures=gate_result.failures,
    )

    if not gate_result.passed:
        log.warning("lgbm_promotion_failed", failures=gate_result.failures)
        return result  # No artifacts saved — caller checks result.promoted

    # --- Save artifacts (only on promotion) ---
    artifact_dir = _MODELS_DIR / model_version
    artifact_dir.mkdir(parents=True, exist_ok=True)

    ml_path = artifact_dir / "moneyline.pkl"
    tot_path = artifact_dir / "totals.pkl"

    with open(ml_path, "wb") as f:
        pickle.dump({
            "model": ml_model,
            "calibrator": calibrator,
            "medians": medians,
            "feature_keys": _FEATURE_KEYS,
        }, f)
    with open(tot_path, "wb") as f:
        pickle.dump({"model": tot_model, "medians": medians, "feature_keys": _FEATURE_KEYS}, f)

    metadata = {
        "model_version": model_version,
        "created_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "train_end_date": ds.train_end_date.isoformat(),
        "val_start_date": ds.val_start_date.isoformat(),
        "val_end_date": ds.val_end_date.isoformat(),
        "test_start_date": ds.test_start_date.isoformat(),
        "feature_keys": _FEATURE_KEYS,
        "medians": medians,
        "moneyline_metrics": result.moneyline_metrics,
        "totals_metrics": result.totals_metrics,
        "promoted": True,
    }
    with open(artifact_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    result.moneyline_artifact = ml_path
    result.totals_artifact = tot_path
    log.info("lgbm_artifacts_saved", dir=str(artifact_dir))
    return result
