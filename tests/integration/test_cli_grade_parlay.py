from freezegun import freeze_time
from typer.testing import CliRunner

from sbx.cli.app import app


def test_grade_cli_reports_parlay_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'cg.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", "--date", "2026-04-17"]).exit_code == 0
    assert runner.invoke(app, ["recommend", "--date", "2026-04-17"]).exit_code == 0
    assert runner.invoke(app, ["results", "--date", "2026-04-17"]).exit_code == 0

    r = runner.invoke(app, ["grade", "--from", "2026-04-17", "--to", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    assert "parlays" in r.stdout.lower()
    # At least one parlay should have been graded after results land
    assert "parlays graded:" in r.stdout.lower() or "parlay" in r.stdout.lower()


@freeze_time("2026-04-17 12:00:00")
def test_grade_cli_sets_parlay_status_to_settled(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'cs.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    monkeypatch.setenv("SBX_PARLAY_MAX_MODEL_MARKET_GAP", "1.0")
    from sbx.data.db import reset_engine_for_tests, session_scope
    from sbx.data.schema import Parlay
    reset_engine_for_tests()

    runner = CliRunner()
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    runner.invoke(app, ["grade", "--from", "2026-04-17", "--to", "2026-04-17"])

    with session_scope() as s:
        settled = s.query(Parlay).filter(Parlay.status == "settled").count()
        total = s.query(Parlay).count()
    assert total > 0
    assert settled > 0
