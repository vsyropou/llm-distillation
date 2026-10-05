"""Tests for the `pipeline` CLI."""

from unittest.mock import patch

from typer.testing import CliRunner

from app.__main__ import app

runner = CliRunner()


class TestRun:
    def test_missing_spec_raises(self):
        ## WHEN: invoking without a spec argument
        result = runner.invoke(app, ["pipeline", "run"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "Missing argument" in result.output

    def test_nonexistent_spec_raises(self):
        ## WHEN: the spec path does not exist
        result = runner.invoke(app, ["pipeline", "run", "nope.yaml"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "does not exist" in result.output

    def test_value_error_is_caught_and_printed(self, tmp_path):
        ## GIVEN: a spec file and a factory that raises ValueError
        spec = tmp_path / "spec.yaml"
        spec.write_text("")

        ## WHEN: invoking the run command
        with patch("app.cli.pipeline.create_pipeline_from_config", side_effect=ValueError("boom")):
            result = runner.invoke(app, ["pipeline", "run", str(spec)])

        ## THEN: the error is caught and printed, exit 0
        assert result.exit_code == 0
        assert "boom" in result.output
