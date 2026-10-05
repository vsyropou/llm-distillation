"""Tests for the `model` CLI."""

from unittest.mock import patch

from typer.testing import CliRunner

from app.__main__ import app

runner = CliRunner()


class TestTune:
    def test_missing_base_model_raises(self):
        ## WHEN: invoking without a base model argument
        result = runner.invoke(app, ["model", "tune"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "Missing argument" in result.output

    def test_missing_data_raises(self):
        ## WHEN: invoking without --data
        result = runner.invoke(app, ["model", "tune", "Qwen/Qwen2.5-0.5B-Instruct"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "Missing option" in result.output or "--data" in result.output

    def test_invalid_base_model_raises(self):
        ## WHEN: the base model is not a known HF id
        result = runner.invoke(app, ["model", "tune", "foo/bar", "--data", "x.jsonl"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2

    def test_value_error_is_caught_and_printed(self, tmp_path):
        ## GIVEN: data and params files, and a tuner that raises ValueError
        data = tmp_path / "data.jsonl"
        data.write_text("{}")
        params = tmp_path / "params.yaml"
        params.write_text("lora_config: {}")

        ## WHEN: invoking the tune command
        with patch("app.cli.model.t.run_tuning", side_effect=ValueError("boom")):
            result = runner.invoke(
                app,
                ["model", "tune", "Qwen/Qwen2.5-0.5B-Instruct", "--data", str(data), "--params", str(params)],
            )

        ## THEN: the error is caught and printed, exit 0
        assert result.exit_code == 0
        assert "boom" in result.output


class TestScore:
    def test_missing_model_option_raises(self, tmp_path):
        ## GIVEN: a spec file
        spec = tmp_path / "spec.yaml"
        spec.write_text("")

        ## WHEN: invoking without --model
        result = runner.invoke(app, ["model", "score", str(spec)])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "--model" in result.output

    def test_missing_spec_raises(self):
        ## WHEN: invoking without a spec argument
        result = runner.invoke(app, ["model", "score"])

        ## THEN: typer rejects with a usage error
        assert result.exit_code == 2
        assert "Missing argument" in result.output

    def test_value_error_is_caught_and_printed(self, tmp_path):
        ## GIVEN: a spec file and a factory that raises ValueError
        spec = tmp_path / "spec.yaml"
        spec.write_text("")

        ## WHEN: invoking the score command
        with patch("app.cli.model.create_pipeline_from_config", side_effect=ValueError("boom")):
            result = runner.invoke(app, ["model", "score", str(spec), "--model", "Qwen/Qwen2.5-0.5B-Instruct"])

        ## THEN: the error is caught and printed, exit 0
        assert result.exit_code == 0
        assert "boom" in result.output
