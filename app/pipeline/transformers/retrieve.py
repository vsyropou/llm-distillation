from typing import Any, ClassVar
from urllib.parse import urlparse

from pydantic import Field

from app.pipeline.transformers.base import Transformer
from app.pipeline.transformers.clients.base import SearchClientConfig
from app.pipeline.transformers.clients.factory import build_search_client
from app.schemas import Document


class RetrievalTransformer(Transformer):
    """Retrieve web context for a document using Brave LLM Context."""

    name: ClassVar[str] = "retrieval"
    description: ClassVar[str] = "Retrieves web context using Brave Search."

    search: SearchClientConfig
    top_k: int = Field(3, ge=1, le=10)
    max_tokens: int = Field(2000, ge=1)

    blocked_domains: list[str] = Field(
        default_factory=lambda: [
            "politifact.com",
            "snopes.com",
            "factcheck.org",
        ],
        description="Domains to block",
    )

    def _blocked(self, url: str) -> bool:
        """Return True when the URL host equals or sits under any blocked domain."""
        domain = urlparse(url).netloc.lower()
        return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in self.blocked_domains)

    def _format_evidence(self, response: dict[str, Any]) -> str:
        """Build indexed Source blocks from un-blocked grounding results."""
        results = [r for r in response.get("grounding", {}).get("generic", []) if not self._blocked(r.get("url", ""))]

        blocks = []

        for i, result in enumerate(results, start=1):
            snippets = "\n\n".join(result.get("snippets", []))

            blocks.append(
                f"""\
    [Source {i}]
    Title: {result.get("title", "")}
    URL: {result.get("url", "")}
    Evidence:
    {snippets}"""
            )

        return "\n\n".join(blocks)

    def transform(self, document: Document) -> list[Document]:
        """Build a query from speaker/source/context, fetch grounding, and attach retrieval metadata."""
        query = " ".join(
            filter(
                None,
                [
                    document.metadata.get("speaker_name"),
                    document.source,
                    document.metadata.get("statement_context"),
                ],
            )
        )

        client = build_search_client(self.search)
        response = client.llm_context(query, max_urls=self.top_k, max_tokens=self.max_tokens)

        evidence = self._format_evidence(response)

        retrieval = {
            "query": query,
            "evidence": evidence,
            "raw": response,
        }

        return [
            Document(
                source=document.source,
                metadata={**document.metadata.copy(), "retrieval": retrieval},
                messages=document.messages,
                split=document.split,
            )
        ]
