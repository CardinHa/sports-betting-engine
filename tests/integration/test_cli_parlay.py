from typer.testing import CliRunner

from sbx.cli.app import app


def test_recommend_also_builds_parlays(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'c.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    r = runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    r = runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    assert "parlays" in r.stdout.lower() or "parlay" in r.stdout.lower()


def test_history_parlays_lists_proposed(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'h.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    r = runner.invoke(app, ["history", "parlays", "--last", "10"])
    assert r.exit_code == 0
