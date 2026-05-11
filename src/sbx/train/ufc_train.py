"""UFC LightGBM training pipeline.

Mirrors the MLB walk_forward approach but uses UFC-specific data:
  - Bout + BoutResult as the outcome source (winner_id / method)
  - matchup_features() from ufc_matchup.py as the feature source
  - Moneyline binary + method-of-victory multiclass (KO/TKO / SUB / DEC)

Chronological 60/20/20 split, no random k-fold.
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
from sbx.data.schema import Bout, BoutResult
from sbx.features.ufc_matchup import UFC_FEATURE_KEYS, matchup_features
from sbx.train.promotion import PromotionGate

log = get_logger(__name__)

_MIN_ROWS = 75
_MODELS_DIR = Path("models")

# Method-of-victory class mapping. NC/DQ/OVERTURNED are excluded from training.
_METHOD_CLASSES: dict[str, int] = {"KO/TKO": 0, "SUB": 1, "DEC": 2}
_METHOD_NAMES = ["ko_tko", "sub", "dec"]  # index → label string
_METHOD_VALID = set(_METHOD_CLASSES.keys())

_DIFF_FEATURES = {"reach_diff", "height_diff", "experience_diff", "elo_diff", "long_layoff_diff", "opp_elo_diff"}


def _flip_features(feats: dict[str, float]) -> dict[str, float]:
    """Swap a_* ↔ b_* and negate differential features (a - b → b - a)."""
    out: dict[str, float] = {}
    for key, val in feats.items():
        if key.startswith("a_"):
            out["b_" + key[2:]] = val
        elif key.startswith("b_"):
            out["a_" + key[2:]] = val
        elif key in _DIFF_FEATURES:
            out[key] = -val
        else:
            out[key] = val
    return out


@dataclass
class UfcTrainResult:
    model_version: str
    moneyline_metrics: dict = field(default_factory=dict)
    promoted: bool = False
    promotion_failures: list[str] = field(default_factory=list)


def load_ufc_training_data(date_from: date, date_to: date) -> list[dict]:
    """Load completed bouts with computed features for training."""
    from sqlalchemy import select

    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc)

    rows: list[dict] = []
    with session_scope() as s:
        bouts = s.execute(
            select(Bout, BoutResult)
            .join(BoutResult, Bout.id == BoutResult.bout_id)
            .where(Bout.status == "completed")
            .where(Bout.event_date >= start)
            .where(Bout.event_date <= end)
            .where(BoutResult.winner_id.isnot(None))
            .order_by(Bout.event_date)
        ).all()

        for bout, result in bouts:
            try:
                feats = matchup_features(
                    fighter_a_id=bout.fighter_a_id,
                    fighter_b_id=bout.fighter_b_id,
                    bout_date=bout.event_date,
                    is_title_fight=bool(bout.is_title_fight),
                    scheduled_rounds=bout.scheduled_rounds,
                    bout_id=bout.id,
                )
            except Exception as e:
                log.warning("ufc_feature_error", bout_id=bout.id, error=str(e))
                continue

            fighter_a_wins = 1 if result.winner_id == bout.fighter_a_id else 0

            # UFCStats always lists the winner first, so all labels would be 1.
            # Deterministically flip half the bouts by bout_id parity to get ~50/50 labels
            # while preserving chronological validity (no data leakage).
            if bout.id % 2 == 0:
                fighter_a_wins = 1 - fighter_a_wins
                feats = _flip_features(feats)

            rows.append({
                "bout_id": bout.id,
                "event_date": bout.event_date,
                "fighter_a_id": bout.fighter_a_id,
                "fighter_b_id": bout.fighter_b_id,
                "fighter_a_wins": fighter_a_wins,
                "features": feats,
            })

    log.info("ufc_training_data_loaded", rows=len(rows), from_date=date_from.isoformat(), to_date=date_to.isoformat())
    return rows


def _walk_forward_split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Chronological 60/20/20 split."""
    n = len(rows)
    if n < _MIN_ROWS:
        raise ValueError(f"Need at least {_MIN_ROWS} bouts, got {n}")
    train_end = int(n * 0.60)
    val_end = int(n * 0.80)
    train, val, test = rows[:train_end], rows[train_end:val_end], rows[val_end:]
    if not train or not val or not test:
        raise ValueError(
            f"_walk_forward_split produced an empty split with {n} rows "
            f"(train={len(train)}, val={len(val)}, test={len(test)}). "
            "Collect more data."
        )
    return train, val, test


def _build_matrix(rows: list[dict], medians: dict[str, float]) -> np.ndarray:
    X = np.zeros((len(rows), len(UFC_FEATURE_KEYS)), dtype=np.float32)
    for i, row in enumerate(rows):
        for j, key in enumerate(UFC_FEATURE_KEYS):
            X[i, j] = row["features"].get(key, medians.get(key, 0.0))
    return X


def _compute_medians(rows: list[dict]) -> dict[str, float]:
    medians: dict[str, float] = {}
    for key in UFC_FEATURE_KEYS:
        vals = [r["features"][key] for r in rows if key in r["features"]]
        medians[key] = float(np.median(vals)) if vals else 0.0
    return medians


def tune_ufc_lgbm(
    date_from: date,
    date_to: date,
    n_trials: int = 60,
) -> dict:
    """Run Optuna to find best LightGBM hyperparameters on the val set.

    Returns a dict of params suitable for passing directly to train_ufc_lgbm
    via the `lgbm_params` argument.
    """
    try:
        import lightgbm as lgb
        import optuna
    except ImportError as e:
        raise ImportError("lightgbm and optuna are required") from e

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    rows = load_ufc_training_data(date_from, date_to)
    train_rows, val_rows, _ = _walk_forward_split(rows)
    medians = _compute_medians(train_rows)
    X_train = _build_matrix(train_rows, medians)
    X_val = _build_matrix(val_rows, medians)
    y_train = np.array([r["fighter_a_wins"] for r in train_rows], dtype=np.float32)
    y_val = np.array([r["fighter_a_wins"] for r in val_rows], dtype=np.float32)

    train_ds = lgb.Dataset(X_train, label=y_train, feature_name=UFC_FEATURE_KEYS, free_raw_data=False)
    val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds, free_raw_data=False)

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 2.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.5),
        }
        model = lgb.train(
            params,
            train_ds,
            valid_sets=[val_ds],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(period=-1)],
        )
        val_preds = model.predict(X_val)
        return float(np.mean((val_preds - y_val) ** 2))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    log.info("ufc_tune_complete", best_brier=round(study.best_value, 4), params=best)
    return best


def train_ufc_lgbm(
    date_from: date,
    date_to: date,
    model_version: str,
    force_promote: bool = False,
    lgbm_params: dict | None = None,
) -> UfcTrainResult:
    """Train UFC moneyline model and save artifact if it passes promotion gate.

    Pass lgbm_params (from tune_ufc_lgbm) to override the defaults.
    """
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError("lightgbm is required: pip install lightgbm") from e

    result = UfcTrainResult(model_version=model_version)

    rows = load_ufc_training_data(date_from, date_to)
    if len(rows) < _MIN_ROWS:
        raise ValueError(f"Insufficient training data: {len(rows)} bouts")

    train_rows, val_rows, test_rows = _walk_forward_split(rows)
    log.info(
        "ufc_split",
        train=len(train_rows),
        val=len(val_rows),
        test=len(test_rows),
        train_end=train_rows[-1]["event_date"].date().isoformat(),
    )

    medians = _compute_medians(train_rows)
    X_train = _build_matrix(train_rows, medians)
    X_val = _build_matrix(val_rows, medians)
    X_test = _build_matrix(test_rows, medians)

    y_train = np.array([r["fighter_a_wins"] for r in train_rows], dtype=np.float32)
    y_val = np.array([r["fighter_a_wins"] for r in val_rows], dtype=np.float32)
    y_test = np.array([r["fighter_a_wins"] for r in test_rows], dtype=np.float32)

    _defaults = {
        "objective": "binary",
        "metric": "binary_logloss",
        "verbosity": -1,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
    }
    params = {**_defaults, **(lgbm_params or {})}
    params.setdefault("objective", "binary")
    params.setdefault("metric", "binary_logloss")
    params.setdefault("verbosity", -1)

    log.info("ufc_lgbm_train_start", train=len(train_rows), val=len(val_rows))
    train_ds = lgb.Dataset(X_train, label=y_train, feature_name=UFC_FEATURE_KEYS)
    val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)
    model = lgb.train(
        params,
        train_ds,
        valid_sets=[val_ds],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)],
    )

    raw_probs = model.predict(X_test)

    from sbx.train.calibrate import IsotonicCalibrator
    calibrator = IsotonicCalibrator()
    val_probs = model.predict(X_val)
    calibrator.fit(val_probs, y_val)
    cal_probs = calibrator.predict(raw_probs)
    # Clip to realistic UFC confidence range — no fight is realistically >85% probability.
    # This also prevents overconfident Kelly staking on heavy favorites.
    cal_probs = np.clip(cal_probs, 0.15, 0.85)

    brier = float(np.mean((cal_probs - y_test) ** 2))
    prob_std = float(np.std(cal_probs))
    result.moneyline_metrics = {
        "brier_score": round(brier, 4),
        "prob_std": round(prob_std, 4),
        "best_iteration": model.best_iteration,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
    }
    log.info("ufc_lgbm_done", **result.moneyline_metrics)

    # UFC-specific gate: looser reliability gap (0.15 vs MLB 0.10) because UFC
    # calibration is inherently noisier with ~800 test samples; min_bin_count=30
    # to skip sparse tail bins that would fail on noise alone.
    gate = PromotionGate(max_brier=0.240, max_reliability_gap=0.15, min_bin_count=30)
    gate_result = gate.evaluate(cal_probs, y_test)
    result.promoted = gate_result.passed
    result.promotion_failures = gate_result.failures

    if not gate_result.passed and not force_promote:
        log.warning("ufc_promotion_failed", failures=gate_result.failures)
        return result

    artifact_dir = _MODELS_DIR / model_version
    artifact_dir.mkdir(parents=True, exist_ok=True)

    ml_path = artifact_dir / "moneyline.pkl"
    with open(ml_path, "wb") as f:
        pickle.dump({
            "model": model,
            "calibrator": calibrator,
            "medians": medians,
            "feature_keys": UFC_FEATURE_KEYS,
        }, f)

    metrics_with_range = {
        **result.moneyline_metrics,
        "train_date_from": date_from.isoformat(),
        "train_date_to": date_to.isoformat(),
    }
    result.moneyline_metrics = metrics_with_range

    metadata = {
        "model_version": model_version,
        "sport": "UFC",
        "created_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "feature_keys": UFC_FEATURE_KEYS,
        "medians": medians,
        "moneyline_metrics": metrics_with_range,
        "promoted": True,
    }
    with open(artifact_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    result.promoted = True
    log.info("ufc_artifacts_saved", directory=str(artifact_dir))
    return result


# ---------------------------------------------------------------------------
# Method-of-victory (MoV) model
# ---------------------------------------------------------------------------

def load_ufc_mov_training_data(date_from: date, date_to: date) -> list[dict]:
    """Load bouts with method-of-victory labels.

    Unlike the moneyline loader, no feature flipping is applied — method is a
    property of the fight, not of the designated fighter_a/fighter_b ordering.
    Bouts with NC/DQ/OVERTURNED outcomes are excluded.
    """
    from sqlalchemy import select

    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc)

    rows: list[dict] = []
    with session_scope() as s:
        bouts = s.execute(
            select(Bout, BoutResult)
            .join(BoutResult, Bout.id == BoutResult.bout_id)
            .where(Bout.status == "completed")
            .where(Bout.event_date >= start)
            .where(Bout.event_date <= end)
            .where(BoutResult.method.in_(list(_METHOD_VALID)))
            .order_by(Bout.event_date)
        ).all()

        for bout, result in bouts:
            try:
                feats = matchup_features(
                    fighter_a_id=bout.fighter_a_id,
                    fighter_b_id=bout.fighter_b_id,
                    bout_date=bout.event_date,
                    is_title_fight=bool(bout.is_title_fight),
                    scheduled_rounds=bout.scheduled_rounds,
                    bout_id=bout.id,
                )
            except Exception as e:
                log.warning("ufc_mov_feature_error", bout_id=bout.id, error=str(e))
                continue

            label = _METHOD_CLASSES[result.method]
            rows.append({
                "bout_id": bout.id,
                "event_date": bout.event_date,
                "method_label": label,
                "features": feats,
            })

    log.info("ufc_mov_data_loaded", rows=len(rows), from_date=date_from.isoformat(), to_date=date_to.isoformat())
    return rows


def train_ufc_mov_lgbm(
    date_from: date,
    date_to: date,
    model_version: str,
    force_promote: bool = False,
) -> dict:
    """Train UFC method-of-victory multiclass model and save to method.pkl.

    Returns metrics dict. Saves artifact alongside moneyline.pkl in the same
    model_version directory (must exist from a prior moneyline training run).
    """
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError("lightgbm is required: pip install lightgbm") from e

    from sbx.train.calibrate import IsotonicCalibrator

    rows = load_ufc_mov_training_data(date_from, date_to)
    if len(rows) < _MIN_ROWS:
        raise ValueError(f"Insufficient MoV training data: {len(rows)} bouts")

    train_rows, val_rows, test_rows = _walk_forward_split(rows)
    medians = _compute_medians(train_rows)
    X_train = _build_matrix(train_rows, medians)
    X_val = _build_matrix(val_rows, medians)
    X_test = _build_matrix(test_rows, medians)

    y_train = np.array([r["method_label"] for r in train_rows], dtype=np.int32)
    y_val = np.array([r["method_label"] for r in val_rows], dtype=np.int32)
    y_test = np.array([r["method_label"] for r in test_rows], dtype=np.int32)

    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "verbosity": -1,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
    }

    log.info("ufc_mov_train_start", train=len(train_rows), val=len(val_rows))
    train_ds = lgb.Dataset(X_train, label=y_train, feature_name=UFC_FEATURE_KEYS)
    val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)
    model = lgb.train(
        params, train_ds, valid_sets=[val_ds],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(period=-1)],
    )

    # model.predict returns (n_samples, 3) — columns are P(KO/TKO), P(SUB), P(DEC)
    val_probs = model.predict(X_val)   # shape (n_val, 3)
    test_probs = model.predict(X_test) # shape (n_test, 3)

    # Calibrate each class independently with isotonic regression, then renormalize
    calibrators: list[IsotonicCalibrator] = []
    for cls in range(3):
        cal = IsotonicCalibrator()
        y_val_binary = (y_val == cls).astype(np.float32)
        cal.fit(val_probs[:, cls], y_val_binary)
        calibrators.append(cal)

    def calibrate(probs: np.ndarray) -> np.ndarray:
        cal_raw = np.stack([calibrators[c].predict(probs[:, c]) for c in range(3)], axis=1)
        row_sums = cal_raw.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        return cal_raw / row_sums

    cal_test = calibrate(test_probs)

    # Log-loss on test set
    eps = 1e-7
    y_onehot = np.eye(3)[y_test]
    logloss = float(-np.mean(np.sum(y_onehot * np.log(np.clip(cal_test, eps, 1 - eps)), axis=1)))

    # Accuracy
    preds = cal_test.argmax(axis=1)
    accuracy = float((preds == y_test).mean())

    # Class distribution in test
    test_dist = {_METHOD_NAMES[c]: float((y_test == c).mean()) for c in range(3)}
    pred_dist = {_METHOD_NAMES[c]: float((preds == c).mean()) for c in range(3)}

    metrics = {
        "logloss": round(logloss, 4),
        "accuracy": round(accuracy, 4),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "test_label_dist": test_dist,
        "test_pred_dist": pred_dist,
    }
    log.info("ufc_mov_done", **{k: v for k, v in metrics.items() if not isinstance(v, dict)})

    artifact_dir = _MODELS_DIR / model_version
    artifact_dir.mkdir(parents=True, exist_ok=True)

    with open(artifact_dir / "method.pkl", "wb") as f:
        pickle.dump({
            "model": model,
            "calibrators": calibrators,
            "medians": medians,
            "feature_keys": UFC_FEATURE_KEYS,
            "method_names": _METHOD_NAMES,
        }, f)

    # Merge MoV metrics into existing metadata.json if present
    meta_path = artifact_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        meta = {"model_version": model_version, "sport": "UFC"}
    meta["method_metrics"] = metrics
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    log.info("ufc_mov_artifact_saved", directory=str(artifact_dir))
    return metrics
