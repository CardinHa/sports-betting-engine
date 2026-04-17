from typer.testing import CliRunner

from sbx.cli.app import app

runner = CliRunner()


def test_cli_doctor():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "OK" in result.stdout or "sbx" in result.stdout.lower()


def test_cli_ingest_default_mock():
    result = runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    assert result.exit_code == 0
    assert "games" in result.stdout.lower() or "ingest" in result.stdout.lower()


def test_cli_recommend_after_ingest():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    result = runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    assert result.exit_code == 0


def test_cli_show_after_recommend():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    result = runner.invoke(app, ["show", "--date", "2026-04-17"])
    assert result.exit_code == 0
