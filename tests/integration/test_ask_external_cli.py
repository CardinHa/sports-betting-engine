from datetime import date

import pytest
from typer.testing import CliRunner

from sbx.cli.app import app
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_ask_external_structured_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'aske.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, [
        "ask-external", "--game", "NYY@BOS", "--market", "moneyline",
        "--side", "home", "--price", "-150", "--stake", "2.0",
    ])
    assert result.exit_code == 0
    assert "EXTERNAL PICK" in result.stdout
