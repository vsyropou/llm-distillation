"""Tests for LLMTransformer."""

from unittest.mock import MagicMock, patch

import pytest

from app.llms.schemas import OpenAICompatibleConfig
from app.pipeline.transformers.llm import LLMTransformer
from app.schemas import Document
from app.templates import Prompts


@pytest.fixture
def cfg():
    return OpenAICompatibleConfig(model="m", base_url="http://x", api_key="k")


@patch("app.pipeline.transformers.llm.build_client")
class TestLLMTransformer:
    def test_init_builds_client(self, mock_build, cfg):
        mock_build.return_value = MagicMock()
        LLMTransformer(model=cfg, model_role=Prompts.student)
        mock_build.assert_called_once_with(cfg)

    def test_response_format_validation_rejects_invalid(self, mock_build, cfg):
        mock_build.return_value = MagicMock()
        with pytest.raises(ValueError, match="Invalid JSON schema"):
            LLMTransformer(
                model=cfg,
                model_role=Prompts.student,
                response_format={"schema": {"type": "not-a-type"}},
            )

    def test_response_format_validation_accepts_valid(self, mock_build, cfg):
        mock_build.return_value = MagicMock()
        LLMTransformer(
            model=cfg,
            model_role=Prompts.student,
            response_format={"schema": {"type": "object", "properties": {"x": {"type": "string"}}}},
        )

    def test_transform_replaces_source_by_default(self, mock_build, cfg):
        client = MagicMock()
        client.completion.return_value = (["new text"], None)
        mock_build.return_value = client
        t = LLMTransformer(model=cfg, model_role=Prompts.student)

        out = t.transform(Document(source="orig", metadata={"m": 1}))

        assert out[0].source == "new text"
        assert out[0].metadata == {"m": 1}

    def test_transform_metadata_target_merges_dict(self, mock_build, cfg):
        client = MagicMock()
        client.completion.return_value = (['{"verdict": "true"}'], None)
        mock_build.return_value = client
        t = LLMTransformer(
            model=cfg,
            model_role=Prompts.student,
            target="metadata",
            response_format={"json_schema": {"schema": {"type": "object"}}},
        )

        out = t.transform(Document(source="orig", metadata={"m": 1}))

        assert out[0].source == "orig"
        assert out[0].metadata["verdict"] == "true"

    def test_transform_uses_output_key(self, mock_build, cfg):
        client = MagicMock()
        client.completion.return_value = (["not a dict"], None)
        mock_build.return_value = client
        t = LLMTransformer(model=cfg, model_role=Prompts.student, target="metadata", output_key="out")

        out = t.transform(Document(source="orig", metadata={"m": 1}))

        assert out[0].metadata["out"] == "not a dict"
