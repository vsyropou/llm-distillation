import abc
from enum import StrEnum


class Prompt(abc.ABC):
    @classmethod
    @abc.abstractmethod
    def system(cls) -> str:
        pass

    @classmethod
    @abc.abstractmethod
    def user(cls) -> str:
        pass


class Student(Prompt):
    @classmethod
    def system(cls) -> str:
        return "Classify the factual accuracy of the statement. Respond with exactly one label: true or false."

    @classmethod
    def user(cls) -> str:
        return """\
Subjects: {{ metadata.subjects }}
Context: {{ metadata.statement_context }}

Statement:
{{ source }}

Label:"""


class Teacher(Prompt):
    @classmethod
    def system(cls) -> str:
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
        return """\
Speaker: {{ metadata.speaker_name }}
Context: {{ metadata.statement_context }}

Statement:
{{ source }}

Evidence:
{{ evidence }}
"""


class Prompts(StrEnum):
    teacher = "teacher"

    student = "student"

    def build(self) -> Prompt:
        return {"teacher": Teacher, "student": Student}[self]()
