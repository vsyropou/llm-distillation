"""Tests for LLMTransformer."""

import pytest
from pytest_httpserver import HTTPServer

from app.compose.transform.llm import LLMTransformer
from app.llms.schemas import OpenAICompatibleConfig
from app.schemas import DataPoint
from app.templates import Prompts


@pytest.fixture
def cfg(httpserver: HTTPServer):
    return OpenAICompatibleConfig(model="m", base_url=httpserver.url_for(""), api_key="k")


@pytest.fixture
def point():
    return DataPoint(features={"statement": "orig", "label": "true"}, metadata={})


class TestLLMTransformer:
    def test_transform_merges_dict_into_metadata(self, httpserver: HTTPServer, cfg, point):
        ## GIVEN: LLM endpoint returns a JSON dict under a response_format
        httpserver.expect_request("/v1/chat/completions", method="POST").respond_with_json(
            {"choices": [{"message": {"content": '{"verdict": true}'}}]}
        )
        t = LLMTransformer(
            model=cfg,
            model_role=Prompts.student,
            response_format={"json_schema": {"schema": {"type": "object"}}},
        )

        ## WHEN: transform runs
        out = t.transform(point)

        ## THEN: dict merged into metadata, features untouched
        assert out[0].metadata.verdict is True
        assert out[0].features == point.features

    def test_transform_scalar_lands_in_llm_output(self, httpserver: HTTPServer, cfg, point):
        ## GIVEN: LLM endpoint returns plain text (no response_format)
        httpserver.expect_request("/v1/chat/completions", method="POST").respond_with_json(
            {"choices": [{"message": {"content": "not a dict"}}]}
        )
        t = LLMTransformer(model=cfg, model_role=Prompts.student)

        ## WHEN: transform runs
        out = t.transform(point)

        ## THEN: raw text stored under llm_output
        assert out[0].metadata.llm_output == "not a dict"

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
