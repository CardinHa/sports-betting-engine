from datetime import date

import pytest
from freezegun import freeze_time
from typer.testing import CliRunner

from sbx.cli.app import app
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_chat_repl_quit_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'chat.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, ["chat"], input="/quit\n")
    assert result.exit_code == 0


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_chat_repl_pick_then_quit(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'chat2.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, ["chat"], input="/pick 1\nwhy this tier?\n/quit\n")
    assert result.exit_code == 0
    assert "PICK #1" in result.stdout
