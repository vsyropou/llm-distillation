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

TRUTH = {"true", "mostly-true", "half-true"}
FALSE = {"false", "barely-true", "extremely-false"}

_SYSTEM_PROMPT = (
    "You are an unbiased, rigorous fact-checker with the utmost integrity. You judge only facts and evidence, "
    "never political parties, ideologies, perspectives or persons. You NEVER make up information or provide "
    "false information. Respond ONLY with a single JSON object matching "
    '{"is_true": <true or false>}'
)

_USER_TEMPLATE = (
    "Given the following metadata\n"
    "  spearer_name: {{ speaker_name }}\n"
    "  subject: {{ subjects }}\n"
    "  speaker_job: {{ speaker_job }}\n"
    "  speaker_state: {{ speaker_state }}\n"
    "  speaker_affiliation: {{ speaker_affiliation }}\n"
    "  statement_context: {{ statement_context }}\n"
    "Fact-check the statement below. Reply with the JSON object only:\n"
    "{{ source }}"
)


class VerdictPromptTransformer(Transformer):
    """Builds a chat messages list from a document's metadata for fine-tuning fact-check verdicts."""

    name: ClassVar[str] = "verdict-prompt"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    label_field: str = Field(default="Label", description="Metadata field containing the truth label.")

    def _render_user(self, document: Document) -> str:
        return jinja2.Template(_USER_TEMPLATE).render(source=document.source, **document.metadata)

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
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": self._render_user(document)},
            {"role": "assistant", "content": self._build_assistant(document)},
        ]
        return [Document(source=document.source, metadata=document.metadata, messages=messages)]
