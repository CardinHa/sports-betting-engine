"""LightGBM model artifact registry.

Loads versioned artifacts from models/<version>/{moneyline,totals}.pkl.
If the artifact is missing, raises ModelNotFound — callers must not
fall back to the synthetic pipeline; it's better to abstain than ship noise.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from sbx.core.logging import get_logger

log = get_logger(__name__)

# Anchored to the repo root (parents[3] from src/sbx/models/registry.py),
# not the process cwd — a cwd-relative Path("models") silently resolves to
# nothing (ModelNotFound) whenever the process is launched from a different
# working directory (e.g. a cron job, a different shell, or during tests).
# Shared by sbx.train.walk_forward, sbx.evaluation.retrain_trigger,
# sbx.pipelines.recommend_mlb, and sbx.pipelines.recommend_ufc so there is a
# single source of truth for where model artifacts live on disk.
_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


class ModelNotFound(FileNotFoundError):
    pass


def _load_pkl(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ModelNotFound(f"Model artifact not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_moneyline(model_version: str) -> dict[str, Any]:
    """Load moneyline artifact dict: {model, calibrator, medians, feature_keys}."""
    path = _MODELS_DIR / model_version / "moneyline.pkl"
    artifact = _load_pkl(path)
    log.info("model_artifact_loaded", version=model_version, market="moneyline")
    return artifact


def load_totals(model_version: str) -> dict[str, Any]:
    """Load totals artifact dict: {model, medians, feature_keys}."""
    path = _MODELS_DIR / model_version / "totals.pkl"
    artifact = _load_pkl(path)
    log.info("model_artifact_loaded", version=model_version, market="totals")
    return artifact
