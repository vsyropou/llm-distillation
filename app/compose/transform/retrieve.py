from typing import Any, ClassVar
from urllib.parse import urlparse

import httpx
from pydantic import Field, PrivateAttr

from app.compose.transform.interface import ITransformer
from app.schemas import DataPoint, RetrievalMetadata
from app.search.base import SearchClientConfig
from app.search.search import BraveClient


class RetrievalTransformer(ITransformer):
    """Retrieve web context for a document using Brave LLM Context."""

    name: ClassVar[str] = "retrieval"
    description: ClassVar[str] = "Retrieves web context using Brave Search."

    search: SearchClientConfig
    top_k: int = Field(3, ge=1, le=10, description="Max number of URLs Brave should ground against.")
    max_tokens: int = Field(2000, ge=1, description="Max tokens of evidence text to collect from Brave.")
    max_query_chars: int = Field(
        400,
        ge=1,
        # ponytail: 400-char cap, raise if Brave rejects shorter queries.
        description="Truncate the composed search query to this many characters.",
    )

    blocked_domains: list[str] = Field(
        default_factory=list,
        description=(
            "Domain blocklist for grounding sources; URL hosts ending in any of these are dropped from evidence. "
            "Empty by default — PolitiFact/Snopes/FactCheck are the LIAR ground-truth sources and blocking them "
            "is only meaningful for ablation runs."
        ),
    )

    _client: BraveClient | None = PrivateAttr(default=None)

    def _blocked(self, url: str) -> bool:
        """Return True when the URL host equals or sits under any blocked domain. Empty URL is allowed through."""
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

    def _get_client(self) -> BraveClient:
        """Build (once) and cache the search client."""
        if self._client is None:
            self._client = BraveClient(
                api_key=self.search.api_key or "",
                url=self.search.url,
                timeout=int(self.search.timeout),
            )
        return self._client

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Build a query from speaker/statement/context, fetch grounding, attach retrieval metadata.

        On search failure: annotate retrieval=None and pass the datapoint through so
        a downstream teacher-verdict can drop it explicitly.
        """
        query = " ".join(
            filter(
                None,
                [
                    str(p.features.get("speaker") or ""),
                    str(p.features.get("statement") or ""),
                    str(p.features.get("context") or ""),
                ],
            )
        )[: self.max_query_chars]

        retrieval: RetrievalMetadata | None = None
        try:
            response = self._get_client().llm_context(query, max_urls=self.top_k, max_tokens=self.max_tokens)
            retrieval = RetrievalMetadata(
                query=query,
                evidence=self._format_evidence(response),
                raw=response,
            )
        except httpx.HTTPError:
            pass

        metadata = p.metadata.model_copy(update={"retrieval": retrieval})
        return [DataPoint(features=p.features, metadata=metadata)]
