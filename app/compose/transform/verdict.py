from typing import Any, ClassVar

import jinja2
from pydantic import Field

from app.compose.transform.interface import ITransformer
from app.schemas import ChatMessage, ChatRole, DataPoint
from app.templates import Student
from app.types import QUANTIZED_LABELS, Labels

USER_PROMPT = Student.user()
SYSTEM_PROMPT = Student.system()


class TeacherVerdictTransformer(ITransformer):
    """Keep rows where the teacher agrees with the human label at sufficient confidence; attach messages."""

    name: ClassVar[str] = "teacher-verdict"
    description: ClassVar[str] = "Drops ambiguous/disagreeing/low-confidence rows; attaches chat messages to the rest."

    label_field: str = Field("label", description="Features field containing the human truth label.")
    threshold: float = Field(0.80, description="Minimum teacher confidence to accept.", ge=0.0, le=1.0)

    def _render_user(self, document: DataPoint) -> str:
        """Render the student user prompt template with the document."""
        return jinja2.Template(USER_PROMPT).render(document.model_dump())  # type: ignore[no-any-return]

    def _build_assistant(self, human: bool | None) -> str:
        """Emit the assistant verdict as a JSON object: {"verdict": true} or {"verdict": false}."""
        return f'{{"verdict": {str(bool(human)).lower()}}}'

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Emit [] unless the human label maps to a bool, the teacher is sufficient and confident, and agrees."""

        raw = p.features.get(self.label_field)
        raw = raw if isinstance(raw, str) else ""
        try:
            human = QUANTIZED_LABELS[Labels(raw)]
        except (ValueError, KeyError) as e:
            raise ValueError(f"Cannot quantize label '{raw}' according to mapping: {QUANTIZED_LABELS}") from e

        teacher = p.metadata.teacher
        if (
            human is None
            or teacher is None
            or not teacher.evidence_sufficient
            or teacher.confidence < self.threshold
            or QUANTIZED_LABELS[teacher.label] is not human
        ):
            return []

        messages = [
            ChatMessage(role=ChatRole.system, content=SYSTEM_PROMPT),
            ChatMessage(role=ChatRole.user, content=self._render_user(p)),
            ChatMessage(role=ChatRole.assistant, content=self._build_assistant(human)),
        ]

        metadata = p.metadata.model_copy(update={"messages": messages})
        return [DataPoint(features=p.features, metadata=metadata)]


class VerdictTransformer(ITransformer):
    """
    Filter teacher-disagreeing/low-confidence documents, then build chat-format tuning records.

    Drops docs where the human label is ambiguous, the teacher is insufficient, confidence
    is below threshold, or teacher verdict disagrees with the human label. Kept docs get
    three message records (system/user/assistant) under document.messages.
    """

    name: ClassVar[str] = "verdict"
    description: ClassVar[str] = "Emits chat messages: system + user (metadata) + assistant (is_true verdict)."

    label_field: str = Field("label", description="Features field containing the human truth label.")

    def _render_user(self, document: DataPoint) -> str:
        """Render the student user prompt template with the document."""
        return jinja2.Template(USER_PROMPT).render(document.model_dump())  # type: ignore[no-any-return]

    def _build_assistant(self, human: bool | None) -> str:
        """Emit the assistant verdict as a JSON object: {"verdict": true} or {"verdict": false}."""
        return f'{{"verdict": {str(bool(human)).lower()}}}'

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Keep only rows whose human label maps to a boolean; attach chat-format messages."""

        raw = p.features.get(self.label_field)
        raw = raw if isinstance(raw, str) else ""

        try:
            human = QUANTIZED_LABELS[Labels(raw)]
        except (ValueError, KeyError) as e:
            raise ValueError(f"Cannot quantize label '{raw}' according to mapping: {QUANTIZED_LABELS}") from e

        if human is None:
            return []

        messages = [
            ChatMessage(role=ChatRole.system, content=SYSTEM_PROMPT),
            ChatMessage(role=ChatRole.user, content=self._render_user(p)),
            ChatMessage(role=ChatRole.assistant, content=self._build_assistant(human)),
        ]

        metadata = p.metadata.model_copy(update={"messages": messages})
        return [DataPoint(features=p.features, metadata=metadata)]
