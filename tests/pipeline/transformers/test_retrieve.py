"""Tests for BraveClient and RetrievalTransformer."""

from pytest_httpserver import HTTPServer

from app.pipeline.transformers.clients.base import SearchClientConfig
from app.pipeline.transformers.clients.search import BraveClient
from app.pipeline.transformers.retrieve import RetrievalTransformer
from app.schemas import Document


class TestBraveClient:
    def test_llm_context_hits_brave(self, httpserver: HTTPServer):
        ## GIVEN: Brave grounding endpoint returns a payload
        httpserver.expect_request("/res/v1/llm/context", method="GET").respond_with_json(
            {"grounding": {"generic": [{"url": "a"}]}}
        )

        ## WHEN: client.llm_context is called
        c = BraveClient(api_key="k", url=httpserver.url_for("/res/v1/llm/context"))
        out = c.llm_context("query", max_urls=2, max_tokens=100)

        ## THEN: raw JSON returned, headers/params wired correctly
        assert out == {"grounding": {"generic": [{"url": "a"}]}}
        request, _ = httpserver.log[0]
        assert request.headers["X-Subscription-Token"] == "k"
        assert request.args["q"] == "query"
        assert request.args["maximum_number_of_urls"] == "2"
        assert request.args["context_threshold_mode"] == "strict"


class TestRetrievalTransformer:
    def test_transform_uses_client(self, httpserver: HTTPServer):
        ## GIVEN: Brave endpoint returns grounding with blocked + allowed urls
        httpserver.expect_request("/res/v1/llm/context", method="GET").respond_with_json(
            {
                "grounding": {
                    "generic": [
                        {"url": "https://ok.com/a", "title": "A", "snippets": ["s1"]},
                        {"url": "https://snopes.com/b", "title": "B", "snippets": ["s2"]},
                    ]
                }
            }
        )
        cfg = SearchClientConfig(api_key="k", url=httpserver.url_for("/res/v1/llm/context"))
        t = RetrievalTransformer(search=cfg)

        ## WHEN: transform runs
        doc = Document(source="stmt", metadata={"speaker_name": "Somebody"})
        out = t.transform(doc)

        ## THEN: query built, blocked domain filtered from evidence
        retrieval = out[0].metadata["retrieval"]
        assert retrieval["query"] == "Somebody stmt"
        assert "https://ok.com/a" in retrieval["evidence"]
        assert "snopes.com" not in retrieval["evidence"]
