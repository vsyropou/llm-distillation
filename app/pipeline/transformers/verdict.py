from typing import Any, ClassVar

import jinja2
from pydantic import Field

from app.pipeline.transformers.base import Transformer
from app.schemas import Document
from app.templates import Student

USER_PROMPT = Student.user
SYSTEM_PROMPT = Student.system


class VerdictTransformer(Transformer):
    """
    Filter teacher-disagreeing/low-confidence documents, then build chat-format tuning records.

    Drops docs where the human label is ambiguous, the teacher is insufficient, confidence
    is below threshold, or teacher verdict disagrees with the human label. Kept docs get
    three message records (system/user/assistant) under document.messages.
    """

    name: ClassVar[str] = "verdict-prompt"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    label_field: str = Field(default="Label", description="Metadata field containing the human truth label.")
    truthy: set[str] = Field(description="Labels mapping to true.")
    falsy: set[str] = Field(description="Labels mapping to false.")
    teacher: str = Field(default="label", description="Metadata field with the teacher verdict (bool).")
    threshold: float = Field(default=0.80, description="Minimum teacher confidence to accept.")

    def _render_user(self, document: Document) -> str:
        return jinja2.Template(USER_PROMPT).render(document)  # type: ignore[no-any-return]

    def _binary(self, label: object) -> bool | None:
        if label in self.truth:
            return True
        if label in self.false:
            return False
        return None

    def _build_assistant(self, human: bool) -> str:
        return "true" if human else "false"

    def transform(self, document: Document) -> list[Document]:
        """
        Aim at strengthening the signal, meaning: 'the tru false gap'.
        Thus reject ambiguous examples from training.
        """
        human = self._binary(document.metadata.get(self.label_field))
        # No human label
        if human is None:
            return []

        # Search results could not base a fact checking judgment
        if not document.metadata.get(self.sufficient_field):
            return []

        # Confidence on facts is low
        confidence = document.metadata.get(self.confidence_field)
        if not isinstance(confidence, (int, float)) or confidence < self.threshold:
            return []

        # Teacher and human disagreed
        teacher = document.metadata.get(self.teacher)
        if not isinstance(teacher, bool) or teacher != human:
            return []

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._render_user(document)},
            {"role": "assistant", "content": self._build_assistant(human)},
        ]
        return [Document(source=document.source, metadata=document.metadata, messages=messages)]
