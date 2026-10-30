from typing import Any, ClassVar
from urllib.parse import urlparse

from pydantic import Field

from app.compose.transform.clients.base import SearchClientConfig
from app.compose.transform.clients.factory import build_search_client
from app.compose.transform.interface import ITransformer
from app.schemas import DataPoint, RetrievalMetadata


class RetrievalTransformer(ITransformer):
    """Retrieve web context for a document using Brave LLM Context."""

    name: ClassVar[str] = "retrieval"
    description: ClassVar[str] = "Retrieves web context using Brave Search."

    search: SearchClientConfig
    top_k: int = Field(3, ge=1, le=10)
    max_tokens: int = Field(2000, ge=1)
    max_query_chars: int = Field(
        400,
        ge=1,
        description="Truncate the composed search query to this many characters; Brave rejects very long queries.",
    )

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

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Build a query from speaker/statement/context, fetch grounding, attach retrieval metadata."""
        query = " ".join(
            filter(
                None,
                [
                    p.features.get("speaker_description"),
                    p.features.get("statement"),
                    p.features.get("context"),
                ],
            )
        )[: self.max_query_chars]

        client = build_search_client(self.search)
        response = client.llm_context(query, max_urls=self.top_k, max_tokens=self.max_tokens)

        retrieval = RetrievalMetadata(
            query=query,
            evidence=self._format_evidence(response),
            raw=response,
        )

        metadata = p.metadata.model_copy(update={"retrieval": retrieval})
        return [DataPoint(features=p.features, metadata=metadata)]
