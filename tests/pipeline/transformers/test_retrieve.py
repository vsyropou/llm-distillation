"""Tests for BraveClient and RetrievalTransformer."""

from unittest.mock import MagicMock, patch

from app.pipeline.transformers.clients.base import SearchClientConfig
from app.pipeline.transformers.clients.search import BraveClient
from app.pipeline.transformers.retrieve import RetrievalTransformer
from app.schemas import Document


class TestBraveClient:
    @patch("app.pipeline.transformers.clients.search.httpx.Client")
    def test_llm_context_hits_brave(self, mock_client_cls):
        ## GIVEN: Brave grounding endpoint returns a payload
        resp = MagicMock()
        resp.json.return_value = {"grounding": {"generic": [{"url": "a"}], "other": "ignored"}}
        mock_client_cls.return_value.__enter__.return_value.get.return_value = resp

        ## WHEN: client.llm_context is called
        c = BraveClient(api_key="k", url="https://api.search.brave.com/res/v1/llm/context")
        out = c.llm_context("query", max_urls=2, max_tokens=100)

        ## THEN: raw JSON returned, headers/params wired correctly
        assert out == {"grounding": {"generic": [{"url": "a"}], "other": "ignored"}}
        call = mock_client_cls.return_value.__enter__.return_value.get.call_args
        assert call.kwargs["headers"]["X-Subscription-Token"] == "k"
        assert call.kwargs["params"]["q"] == "query"
        assert call.kwargs["params"]["maximum_number_of_urls"] == 2
        assert call.kwargs["params"]["context_threshold_mode"] == "strict"


class TestRetrievalTransformer:
    @patch("app.pipeline.transformers.retrieve.build_search_client")
    def test_transform_uses_client(self, mock_build):
        ## GIVEN: mocked search client returning grounding payload
        client = MagicMock()
        client.llm_context.return_value = {
            "grounding": {
                "generic": [
                    {"url": "https://ok.com/a", "title": "A", "snippets": ["s1"]},
                    {"url": "https://snopes.com/b", "title": "B", "snippets": ["s2"]},
                ]
            }
        }
        mock_build.return_value = client
        t = RetrievalTransformer(search=SearchClientConfig(api_key="k"))

        ## WHEN: transform runs
        doc = Document(source="stmt", metadata={"speaker_name": "Somebody"})
        out = t.transform(doc)

        ## THEN: blocked domains filtered, query built, metadata populated
        client.llm_context.assert_called_once_with("Somebody stmt", max_urls=t.top_k, max_tokens=t.max_tokens)
        retrieval = out[0].metadata["retrieval"]
        assert retrieval["query"] == "Somebody stmt"
        assert "https://ok.com/a" in retrieval["evidence"]
        assert "snopes.com" not in retrieval["evidence"]
