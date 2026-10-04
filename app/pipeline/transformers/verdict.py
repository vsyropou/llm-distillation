"""
Transformer that builds chat-format tuning records from documents.

Reads statement from document.source, metadata fields from document.metadata, writes three
message records (system/user/assistant) under document.metadata.messages. Companion to the
factcheck fine-tuning pipeline.
"""

import json
from typing import Any, ClassVar

import jinja2
from pydantic import Field

from app.pipeline.transformers.base import Transformer
from app.schemas import Document
from app.templates import SYSTEM_PROMPT, USER_PROMPT

TRUTH = {"true", "mostly-true", "half-true"}
FALSE = {"false", "barely-true", "extremely-false"}


class VerdictPromptTransformer(Transformer):
    """Builds a chat messages list from a document's metadata for fine-tuning fact-check verdicts."""

    name: ClassVar[str] = "verdict-prompt"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    label_field: str = Field(default="Label", description="Metadata field containing the truth label.")

    def _render_user(self, document: Document) -> str:
        return jinja2.Template(USER_PROMPT).render(document)

    def _build_assistant(self, document: Document) -> str:
        label = document.metadata.get(self.label_field)
        if not isinstance(label, str):
            raise ValueError(f"Missing label on document: {label!r}")
        if label in TRUTH:
            is_true = True
        elif label in FALSE:
            is_true = False
        else:
            raise ValueError(f"Unknown label: {label!r}")
        return json.dumps({"is_true": is_true})

    def transform(self, document: Document) -> list[Document]:

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._render_user(document)},
            {"role": "assistant", "content": self._build_assistant(document)},
        ]
        return [Document(source=document.source, metadata=document.metadata, messages=messages)]
