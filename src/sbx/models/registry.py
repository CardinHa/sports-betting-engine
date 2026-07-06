"""LightGBM model artifact registry.

Loads versioned artifacts from ``models/<version>/``. Artifacts are saved in
a native, non-pickle format:

  - the LightGBM booster as its own text format (``*_model.txt``, via
    ``Booster.save_model`` / ``lgb.Booster(model_file=...)``) — no
    arbitrary-code-execution surface and no cross-version pickle fragility.
  - the isotonic calibrator as plain JSON (``*_calibrator.json`` /
    ``*_calibrators.json``) — just the fitted threshold arrays, replayed at
    load time with a small piecewise-linear interpolator.
  - medians / feature_keys / method_names as plain JSON (``*_meta.json``).

For backward compatibility, loaders try the native format first and fall
back to a legacy ``.pkl`` (with a ``DeprecationWarning``) when no native
artifact exists yet. Run ``sbx models migrate`` to convert an existing
artifact directory in place.

If the artifact is missing entirely, raises ModelNotFound — callers must not
fall back to the synthetic pipeline; it's better to abstain than ship noise.
"""
from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from sbx.core.logging import get_logger

log = get_logger(__name__)

# Anchored to the repo root (parents[3] from src/sbx/models/registry.py),
# not the process cwd — a cwd-relative Path("models") silently resolves to
# nothing (ModelNotFound) whenever the process is launched from a different
# working directory (e.g. a cron job, a different shell, or during tests).
# Shared by sbx.train.walk_forward, sbx.train.ufc_train,
# sbx.evaluation.retrain_trigger, sbx.pipelines.recommend_mlb, and
# sbx.pipelines.recommend_ufc so there is a single source of truth for where
# model artifacts live on disk.
_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


class ModelNotFound(FileNotFoundError):
    pass


def artifact_dir(model_version: str) -> Path:
    """Directory a given model version's artifacts live in (created on save)."""
    return _MODELS_DIR / model_version


# ---------------------------------------------------------------------------
# Native isotonic calibrator replay — no sklearn object is pickled.
# ---------------------------------------------------------------------------

class NativeIsotonicCalibrator:
    """Replays a fitted isotonic calibrator from its threshold arrays alone.

    Piecewise-linear interpolation between ``x_thresholds``/``y_thresholds``,
    clamped to the boundary prediction outside the fitted range — this is
    exactly sklearn's ``IsotonicRegression(out_of_bounds="clip")`` behavior,
    reproduced with plain ``numpy.interp`` so nothing needs to be pickled.
    """

    def __init__(self, x_thresholds: Any, y_thresholds: Any) -> None:
        self._x = np.asarray(x_thresholds, dtype=np.float64)
        self._y = np.asarray(y_thresholds, dtype=np.float64)

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        return np.clip(np.interp(raw_probs, self._x, self._y), 0.0, 1.0)

    def thresholds(self) -> tuple[np.ndarray, np.ndarray]:
        return self._x, self._y

    def to_json_dict(self) -> dict[str, list[float]]:
        return {"x_thresholds": self._x.tolist(), "y_thresholds": self._y.tolist()}

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> "NativeIsotonicCalibrator":
        return cls(d["x_thresholds"], d["y_thresholds"])

    @classmethod
    def from_fitted(cls, calibrator: Any) -> "NativeIsotonicCalibrator":
        """Build from any object exposing ``.thresholds()`` (duck-typed —
        matches both ``sbx.train.calibrate.IsotonicCalibrator`` and this
        class itself, so a loaded artifact can be re-saved losslessly)."""
        x, y = calibrator.thresholds()
        return cls(x, y)


# ---------------------------------------------------------------------------
# Legacy pickle loading (fallback only)
# ---------------------------------------------------------------------------

def _load_pkl(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ModelNotFound(f"Model artifact not found: {path}")
    warnings.warn(
        f"Loading legacy pickle model artifact at {path}. Pickle artifacts are "
        "arbitrary-code-execution risk and version-fragile. Run `sbx models migrate` "
        "to convert to the native text/JSON format.",
        DeprecationWarning,
        stacklevel=3,
    )
    with open(path, "rb") as f:
        return pickle.load(f)


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Moneyline (binary LightGBM + isotonic calibrator + medians/feature_keys)
# ---------------------------------------------------------------------------

def save_moneyline(
    model_version: str, *, model: Any, calibrator: Any, medians: dict, feature_keys: list,
) -> Path:
    """Save a moneyline artifact in the native format. Returns the artifact dir."""
    out_dir = artifact_dir(model_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / "moneyline_model.txt"))
    native_cal = NativeIsotonicCalibrator.from_fitted(calibrator)
    _write_json(out_dir / "moneyline_calibrator.json", native_cal.to_json_dict())
    _write_json(out_dir / "moneyline_meta.json", {"medians": medians, "feature_keys": feature_keys})
    log.info("model_artifact_saved", version=model_version, market="moneyline", format="native")
    return out_dir


def _load_moneyline_native(out_dir: Path) -> dict[str, Any]:
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(out_dir / "moneyline_model.txt"))
    calibrator = NativeIsotonicCalibrator.from_json_dict(_read_json(out_dir / "moneyline_calibrator.json"))
    meta = _read_json(out_dir / "moneyline_meta.json")
    return {
        "model": model,
        "calibrator": calibrator,
        "medians": meta["medians"],
        "feature_keys": meta["feature_keys"],
    }


def load_moneyline(model_version: str) -> dict[str, Any]:
    """Load moneyline artifact dict: {model, calibrator, medians, feature_keys}."""
    out_dir = artifact_dir(model_version)
    if (out_dir / "moneyline_model.txt").exists():
        artifact = _load_moneyline_native(out_dir)
        log.info("model_artifact_loaded", version=model_version, market="moneyline", format="native")
        return artifact
    artifact = _load_pkl(out_dir / "moneyline.pkl")
    log.info("model_artifact_loaded", version=model_version, market="moneyline", format="pickle")
    return artifact


# ---------------------------------------------------------------------------
# Totals (regression LightGBM + medians/feature_keys, no calibrator)
# ---------------------------------------------------------------------------

def save_totals(model_version: str, *, model: Any, medians: dict, feature_keys: list) -> Path:
    out_dir = artifact_dir(model_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / "totals_model.txt"))
    _write_json(out_dir / "totals_meta.json", {"medians": medians, "feature_keys": feature_keys})
    log.info("model_artifact_saved", version=model_version, market="totals", format="native")
    return out_dir


def _load_totals_native(out_dir: Path) -> dict[str, Any]:
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(out_dir / "totals_model.txt"))
    meta = _read_json(out_dir / "totals_meta.json")
    return {"model": model, "medians": meta["medians"], "feature_keys": meta["feature_keys"]}


def load_totals(model_version: str) -> dict[str, Any]:
    """Load totals artifact dict: {model, medians, feature_keys}."""
    out_dir = artifact_dir(model_version)
    if (out_dir / "totals_model.txt").exists():
        artifact = _load_totals_native(out_dir)
        log.info("model_artifact_loaded", version=model_version, market="totals", format="native")
        return artifact
    artifact = _load_pkl(out_dir / "totals.pkl")
    log.info("model_artifact_loaded", version=model_version, market="totals", format="pickle")
    return artifact


# ---------------------------------------------------------------------------
# UFC method-of-victory (multiclass LightGBM + 3 isotonic calibrators)
# ---------------------------------------------------------------------------

def save_method(
    model_version: str, *, model: Any, calibrators: list, medians: dict,
    feature_keys: list, method_names: list,
) -> Path:
    out_dir = artifact_dir(model_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / "method_model.txt"))
    native_cals = [NativeIsotonicCalibrator.from_fitted(c) for c in calibrators]
    _write_json(out_dir / "method_calibrators.json", {"calibrators": [c.to_json_dict() for c in native_cals]})
    _write_json(
        out_dir / "method_meta.json",
        {"medians": medians, "feature_keys": feature_keys, "method_names": method_names},
    )
    log.info("model_artifact_saved", version=model_version, market="method", format="native")
    return out_dir


def _load_method_native(out_dir: Path) -> dict[str, Any]:
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(out_dir / "method_model.txt"))
    cal_data = _read_json(out_dir / "method_calibrators.json")
    calibrators = [NativeIsotonicCalibrator.from_json_dict(c) for c in cal_data["calibrators"]]
    meta = _read_json(out_dir / "method_meta.json")
    return {
        "model": model,
        "calibrators": calibrators,
        "medians": meta["medians"],
        "feature_keys": meta["feature_keys"],
        "method_names": meta["method_names"],
    }


def load_method(model_version: str) -> dict[str, Any] | None:
    """Load the (optional) UFC method-of-victory artifact. Returns None if
    the model version has no method model trained yet (unlike moneyline /
    totals, this artifact is not required)."""
    out_dir = artifact_dir(model_version)
    if (out_dir / "method_model.txt").exists():
        artifact = _load_method_native(out_dir)
        log.info("model_artifact_loaded", version=model_version, market="method", format="native")
        return artifact
    pkl_path = out_dir / "method.pkl"
    if pkl_path.exists():
        artifact = _load_pkl(pkl_path)
        log.info("model_artifact_loaded", version=model_version, market="method", format="pickle")
        return artifact
    return None


# ---------------------------------------------------------------------------
# Migration: convert an existing .pkl-based artifact dir to native format
# ---------------------------------------------------------------------------

def migrate_artifact_dir(model_version: str) -> list[str]:
    """Convert every legacy .pkl artifact in ``models/<model_version>/`` to
    the native format, writing the new files alongside the .pkl (the .pkl is
    left in place for the operator to delete manually once satisfied).

    Returns a list of human-readable action strings describing what was
    written (empty if there was nothing to migrate).
    """
    out_dir = artifact_dir(model_version)
    actions: list[str] = []

    ml_pkl = out_dir / "moneyline.pkl"
    if ml_pkl.exists() and not (out_dir / "moneyline_model.txt").exists():
        artifact = _load_pkl(ml_pkl)
        save_moneyline(
            model_version, model=artifact["model"], calibrator=artifact["calibrator"],
            medians=artifact["medians"], feature_keys=artifact["feature_keys"],
        )
        actions.append(
            f"{model_version}/moneyline.pkl -> moneyline_model.txt + "
            "moneyline_calibrator.json + moneyline_meta.json"
        )

    tot_pkl = out_dir / "totals.pkl"
    if tot_pkl.exists() and not (out_dir / "totals_model.txt").exists():
        artifact = _load_pkl(tot_pkl)
        save_totals(
            model_version, model=artifact["model"],
            medians=artifact["medians"], feature_keys=artifact["feature_keys"],
        )
        actions.append(f"{model_version}/totals.pkl -> totals_model.txt + totals_meta.json")

    method_pkl = out_dir / "method.pkl"
    if method_pkl.exists() and not (out_dir / "method_model.txt").exists():
        artifact = _load_pkl(method_pkl)
        save_method(
            model_version, model=artifact["model"], calibrators=artifact["calibrators"],
            medians=artifact["medians"], feature_keys=artifact["feature_keys"],
            method_names=artifact["method_names"],
        )
        actions.append(
            f"{model_version}/method.pkl -> method_model.txt + "
            "method_calibrators.json + method_meta.json"
        )

    return actions


def migrate_all_artifacts() -> dict[str, list[str]]:
    """Run ``migrate_artifact_dir`` over every model version directory found
    under the models root. Returns {model_version: [actions]} for versions
    that had at least one legacy .pkl to convert."""
    if not _MODELS_DIR.exists():
        return {}
    results: dict[str, list[str]] = {}
    for version_dir in sorted(p for p in _MODELS_DIR.iterdir() if p.is_dir()):
        actions = migrate_artifact_dir(version_dir.name)
        if actions:
            results[version_dir.name] = actions
    return results
