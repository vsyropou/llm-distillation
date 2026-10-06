"""Tests for LLMTransformer."""

import pytest
from pytest_httpserver import HTTPServer

from app.llms.schemas import OpenAICompatibleConfig
from app.pipeline.transformers.llm import LLMTransformer
from app.schemas import Document
from app.templates import Prompts


@pytest.fixture
def cfg(httpserver: HTTPServer):
    return OpenAICompatibleConfig(model="m", base_url=httpserver.url_for(""), api_key="k")


class TestLLMTransformer:
    def test_transform_replaces_source_by_default(self, httpserver: HTTPServer, cfg):
        ## GIVEN: LLM endpoint returns a completion
        httpserver.expect_request("/v1/chat/completions", method="POST").respond_with_json(
            {"choices": [{"message": {"content": "new text"}}]}
        )
        t = LLMTransformer(model=cfg, model_role=Prompts.student)

        ## WHEN: transform runs
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: source is replaced, metadata untouched
        assert out[0].source == "new text"
        assert out[0].metadata == {"m": 1}

    def test_transform_metadata_target_merges_dict(self, httpserver: HTTPServer, cfg):
        ## GIVEN: LLM endpoint returns a JSON dict
        httpserver.expect_request("/v1/chat/completions", method="POST").respond_with_json(
            {"choices": [{"message": {"content": '{"verdict": "true"}'}}]}
        )
        t = LLMTransformer(
            model=cfg,
            model_role=Prompts.student,
            target="metadata",
            response_format={"json_schema": {"schema": {"type": "object"}}},
        )

        ## WHEN: transform runs
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: source kept, dict merged into metadata
        assert out[0].source == "orig"
        assert out[0].metadata["verdict"] == "true"

    def test_transform_uses_output_key(self, httpserver: HTTPServer, cfg):
        ## GIVEN: LLM endpoint returns non-dict text with output_key set
        httpserver.expect_request("/v1/chat/completions", method="POST").respond_with_json(
            {"choices": [{"message": {"content": "not a dict"}}]}
        )
        t = LLMTransformer(model=cfg, model_role=Prompts.student, target="metadata", output_key="out")

        ## WHEN: transform runs
        out = t.transform(Document(source="orig", metadata={"m": 1}))

        ## THEN: raw value stored under output_key
        assert out[0].metadata["out"] == "not a dict"

    def test_response_format_validation_rejects_invalid(self, cfg):
        ## GIVEN: a config
        ## WHEN: response_format schema has an invalid type
        ## THEN: init raises ValueError
        with pytest.raises(ValueError, match="Invalid JSON schema"):
            LLMTransformer(
                model=cfg,
                model_role=Prompts.student,
                response_format={"schema": {"type": "not-a-type"}},
            )

    def test_response_format_validation_accepts_valid(self, cfg):
        ## GIVEN: a valid object schema
        ## WHEN/THEN: init succeeds
        LLMTransformer(
            model=cfg,
            model_role=Prompts.student,
            response_format={"schema": {"type": "object", "properties": {"x": {"type": "string"}}}},
        )
