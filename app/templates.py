import abc
from enum import StrEnum


class Prompt(abc.ABC):
    """Abstract pair of jinja-capable system/user prompt templates."""

    @classmethod
    @abc.abstractmethod
    def system(cls) -> str:
        """Return the system prompt template."""
        pass

    @classmethod
    @abc.abstractmethod
    def user(cls) -> str:
        """Return the user prompt template."""
        pass


class Student(Prompt):
    """Prompt for the binary true/false classifier (student model)."""

    @classmethod
    def system(cls) -> str:
        """Binary classification instruction; reply is a JSON object with a single `verdict` boolean."""
        return (
            "Classify the factual accuracy of the statement. "
            "Respond with a single JSON object of the form {\"verdict\": true} or {\"verdict\": false} "
            "and nothing else."
        )

    @classmethod
    def user(cls) -> str:
        """Template over subjects, statement_context, and source."""
        return """\
Subjects: {{ features.subject }}
Context: {{ features.context }}
Speaker: {{ features.speaker_description }}

Statement:
{{ features.statement }}

Label:"""


class Teacher(Prompt):
    """Prompt for the teacher model producing 6-point labels plus evidence sufficiency."""

    @classmethod
    def system(cls) -> str:
        """Six-point fact-checking rubric with evidence-sufficiency instruction."""
        return """\
You are a fact-checking assistant.

Evaluate the factual accuracy of the statement using only the supplied
context and evidence.

Choose exactly one rating:
true, mostly-true, half-true, barely-true, false, extremely-false.

Definitions:
- true: accurate with no significant qualification.
- mostly-true: accurate overall but needs a minor clarification or correction.
- half-true: partially accurate but omits important details or context.
- barely-true: contains an element of truth but is substantially misleading.
- false: factually inaccurate.
- extremely-false: clearly false to an extreme or absurd degree.

If the evidence is insufficient to make a reliable determination, indicate
that the evidence is insufficient.

Do not infer truth from the speaker's identity, political affiliation,
reputation, or party.
"""

    @classmethod
    def user(cls) -> str:
        """Template over features and metadata.retrieval.evidence from a DataPoint."""
        return """\
Speaker: {{ features.speaker_description }}
Context: {{ features.context }}

Statement:
{{ features.statement }}

Evidence:
{{ metadata.retrieval.evidence }}
"""


class Prompts(StrEnum):
    """Registry of available prompt templates (teacher, student)."""

    teacher = "teacher"

    student = "student"

    def build(self) -> Prompt:
        """Instantiate the prompt class matching this enum value."""
        return {"teacher": Teacher, "student": Student}[self]()
