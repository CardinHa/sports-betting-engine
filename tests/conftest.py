from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBX_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SBX_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SBX_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'test.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "true")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    from sbx.core.config import get_settings
    from sbx.data.db import reset_engine_for_tests
    get_settings.cache_clear()
    reset_engine_for_tests()
