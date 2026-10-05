"""Tests for LLMTransformer."""

from unittest.mock import MagicMock, patch

import pytest

from app.llms.schemas import OpenAICompatibleConfig
from app.pipeline.transformers.llm import LLMTransformer
from app.schemas import Document


@pytest.fixture
def cfg():
    return OpenAICompatibleConfig(model="m", base_url="http://x", api_key="k")


@patch("app.pipeline.transformers.llm.build_client")
class TestLLMTransformer:
    def test_init_builds_client(self, mock_build, cfg):
        ## GIVEN: a mocked client factory
        mock_build.return_value = MagicMock()

        ## WHEN: the transformer is instantiated
        t = LLMTransformer(model=cfg, user_prompt_template="do {{ source }}")

        ## THEN: the template is stored and build_client invoked once with the config
        assert t.user_prompt_template == "do {{ source }}"
        mock_build.assert_called_once_with(cfg)

    def test_response_format_validation_rejects_invalid(self, mock_build, cfg):
        ## GIVEN: a mocked client factory
        mock_build.return_value = MagicMock()

        ## WHEN: the JSON schema 'type' is invalid
        ## THEN: init raises ValueError
        with pytest.raises(ValueError, match="Invalid JSON schema"):
            LLMTransformer(model=cfg, response_format={"schema": {"type": "not-a-type"}})

    def test_response_format_validation_accepts_valid(self, mock_build, cfg):
        ## GIVEN: a mocked client factory
        mock_build.return_value = MagicMock()

        ## WHEN / THEN: a well-formed object schema parses without raising
        LLMTransformer(
            model=cfg, response_format={"schema": {"type": "object", "properties": {"x": {"type": "string"}}}}
        )

    def test_invalid_jinja_template_raises(self, mock_build, cfg):
        ## GIVEN: a mocked client factory
        mock_build.return_value = MagicMock()

        ## WHEN: the user_prompt_template is unparseable Jinja
        ## THEN: init raises ValueError
        with pytest.raises(ValueError, match="Invalid Jinja2 template"):
            LLMTransformer(model=cfg, user_prompt_template="{{ unclosed")

    def test_transform_replaces_source_by_default(self, mock_build, cfg):
        ## GIVEN: a client returning new text
        client = MagicMock()
        client.completion.return_value = (["new text"], None)
        mock_build.return_value = client
        t = LLMTransformer(model=cfg, user_prompt_template="u")

        ## WHEN: transform is called
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: source is replaced, metadata untouched
        assert out[0].source == "new text"
        assert out[0].metadata == {"m": 1}

    def test_transform_metadata_target_merges_dict(self, mock_build, cfg):
        ## GIVEN: a client returning a JSON dict and target='metadata'
        client = MagicMock()
        client.completion.return_value = (['{"verdict": "true"}'], None)
        mock_build.return_value = client
        t = LLMTransformer(
            model=cfg,
            target="metadata",
            response_format={"json_schema": {"schema": {"type": "object"}}},
        )

        ## WHEN: transform is called
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: source untouched, dict merged into metadata
        assert out[0].source == "orig"
        assert out[0].metadata["verdict"] == "true"

    def test_transform_uses_output_key(self, mock_build, cfg):
        ## GIVEN: a client returning a non-dict and an explicit output_key
        client = MagicMock()
        client.completion.return_value = (["not a dict"], None)
        mock_build.return_value = client
        t = LLMTransformer(model=cfg, target="metadata", output_key="out")

        ## WHEN: transform is called
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: the value lands under the output_key in metadata
        assert out[0].metadata["out"] == "not a dict"
