from typing import Any, ClassVar

import jinja2
from pydantic import Field

from app.pipeline.transformers.base import Transformer
from app.schemas import Document
from app.templates import Student

USER_PROMPT = Student.user()
SYSTEM_PROMPT = Student.system()


class TeacherVerdictTransformer(Transformer):
    """
    Filter teacher-disagreeing/low-confidence documents, then build chat-format tuning records.

    Drops docs where the human label is ambiguous, the teacher is insufficient, confidence
    is below threshold, or teacher verdict disagrees with the human label. Kept docs get
    three message records (system/user/assistant) under document.messages.
    """

    name: ClassVar[str] = "teacher-verdict"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    truthy: set[str] = Field(description="Labels mapping to true.")
    falsy: set[str] = Field(description="Labels mapping to false.")
    label_field: str = Field("Label", description="Metadata field containing the human truth label.")
    teacher_field: str = Field("teacher", description="Metadata field name containing the teacher response.")
    teacher_label: str = Field("label", description="Metadata field name with the teacher verdict (bool).")
    teacher_sufficient: str = Field(
        "evidence_sufficient",
        description="Metadata field name indicating that teacher had sufficient facts to make a decision",
    )
    teacher_confidence: str = Field("confidence", description="Metadata field name indicating the teacher's confidece")
    threshold: float = Field(0.80, description="Minimum teacher confidence to accept.")

    def _render_user(self, document: Document) -> str:
        """Render the student user prompt template with the document."""
        return jinja2.Template(USER_PROMPT).render(document)  # type: ignore[no-any-return]

    def _binary(self, label: object) -> bool | None:
        """Map a raw label to True/False, or None when it falls outside both sets."""
        if label in self.truthy:
            return True
        if label in self.falsy:
            return False
        return None

    def _build_assistant(self, human: bool) -> str:
        """Emit the assistant verdict string 'true' or 'false'."""
        return "true" if human else "false"

    def transform(self, document: Document) -> list[Document]:
        """
        Aim at strengthening the signal, meaning: 'the tru false gap'.
        Thus reject ambiguous examples from training.
        """

        meta = document.metadata

        human_label = meta.get(self.label_field)
        binary_human_label = self._binary(human_label)

        if teacher := meta.get(self.teacher_field, None):
            teacher_label = teacher.get(self.teacher_label, None)
            sufficient = teacher.get(self.teacher_sufficient, None)
            confidence = teacher.get(self.teacher_confidence, None)

        else:
            teacher_label = sufficient = confidence = None

        teacher_binary_label = self._binary(teacher_label)

        # No human label
        if human_label is None:
            return []

        # Search results could not base a fact checking judgment
        if not sufficient:
            return []

        # Confidence on facts is low
        if not isinstance(confidence, (int, float)) or confidence < self.threshold:
            return []

        # Teacher and human disagreed
        if not isinstance(teacher_binary_label, bool) or teacher_binary_label != binary_human_label:
            return []

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._render_user(document)},
            {"role": "assistant", "content": self._build_assistant(binary_human_label)},
        ]

        return [Document(source=document.source, metadata=document.metadata, messages=messages)]


class VerdictTransformer(Transformer):
    """
    Filter teacher-disagreeing/low-confidence documents, then build chat-format tuning records.

    Drops docs where the human label is ambiguous, the teacher is insufficient, confidence
    is below threshold, or teacher verdict disagrees with the human label. Kept docs get
    three message records (system/user/assistant) under document.messages.
    """

    name: ClassVar[str] = "verdict"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    truthy: set[str] = Field(description="Labels mapping to true.")
    falsy: set[str] = Field(description="Labels mapping to false.")
    label_field: str = Field("Label", description="Metadata field containing the human truth label.")

    def _render_user(self, document: Document) -> str:
        """Render the student user prompt template with the document."""
        return jinja2.Template(USER_PROMPT).render(document)  # type: ignore[no-any-return]

    def _binary(self, label: object) -> bool | None:
        """Map a raw label to True/False, or None when it falls outside both sets."""
        if label in self.truthy:
            return True
        if label in self.falsy:
            return False
        return None

    def _build_assistant(self, human: bool | None) -> str:
        """Emit the assistant verdict string 'true' or 'false'."""
        return "true" if human else "false"

    def transform(self, document: Document) -> list[Document]:
        """
        Aim at strengthening the signal, meaning: 'the tru false gap'.
        Thus reject ambiguous examples from training.
        """

        meta = document.metadata

        human_label = meta.get(self.label_field)
        binary_human_label = self._binary(human_label)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._render_user(document)},
            {"role": "assistant", "content": self._build_assistant(binary_human_label)},
        ]

        return [Document(source=document.source, metadata=document.metadata, messages=messages)]
