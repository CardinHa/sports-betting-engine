from typer.testing import CliRunner

from sbx.cli.app import app

runner = CliRunner()


def test_import_sbx_cli_app_succeeds():
    # Regression guard: sbx.cli.app imports sbx.pipelines.recommend_mlb /
    # recommend_ufc and sbx.train.walk_forward at module scope, so a missing
    # symbol in any of those modules breaks *every* CLI invocation at import
    # time. Run the import in a fresh subprocess so this is a true "cold
    # start" check, independent of what's already cached in sys.modules.
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", "import sbx.cli.app"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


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


def test_cli_results():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    result = runner.invoke(app, ["results", "--date", "2026-04-17"])
    assert result.exit_code == 0
    assert "results" in result.stdout.lower() or "stored" in result.stdout.lower()


def test_cli_evaluate():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    result = runner.invoke(app, ["evaluate", "--from", "2026-04-16", "--to", "2026-04-19"])
    assert result.exit_code == 0
    assert "evaluation" in result.stdout.lower() or "brier" in result.stdout.lower()


def test_cli_grade():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    result = runner.invoke(app, ["grade", "--from", "2026-04-16", "--to", "2026-04-19"])
    assert result.exit_code == 0
    assert "graded" in result.stdout.lower() or "hits" in result.stdout.lower()
