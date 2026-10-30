"""Tests for VerdictTransformer and TeacherVerdictTransformer."""

import pytest

from app.compose.transform.verdict import SYSTEM_PROMPT, TeacherVerdictTransformer, VerdictTransformer
from app.schemas import ChatRole, DataPoint, Metadata, TeacherVerdict
from app.types import Labels

TRUTHY = [Labels.TRUE.value, Labels.MOSTLY_TRUE.value]
FALSY = [Labels.BARELY_TRUE.value, Labels.FALSE.value, Labels.EXTREMELY_FALSE.value]


def _point(label: str, teacher: TeacherVerdict | None = None) -> DataPoint:
    return DataPoint(
        features={"label": label, "statement": "x", "subject": "y", "context": "z", "speaker_description": "w"},
        metadata=Metadata(split="train", teacher=teacher),
    )


@pytest.fixture
def t():
    return VerdictTransformer()


class TestVerdictPrompt:
    @pytest.mark.parametrize("label", TRUTHY)
    def test_truthy_label_yields_true_assistant(self, t, label):
        out = t.transform(_point(label))

        assert out[0].metadata.messages is not None
        assert out[0].metadata.messages[0].role == ChatRole.system
        assert out[0].metadata.messages[0].content == SYSTEM_PROMPT
        assert out[0].metadata.messages[2].role == ChatRole.assistant
        assert out[0].metadata.messages[2].content == '{"verdict": true}'

    @pytest.mark.parametrize("label", FALSY)
    def test_falsy_label_yields_false_assistant(self, t, label):
        out = t.transform(_point(label))

        assert out[0].metadata.messages is not None
        assert out[0].metadata.messages[2].content == '{"verdict": false}'

    def test_half_true_dropped(self, t):
        assert t.transform(_point(Labels.HALF_TRUE.value)) == []

    def test_missing_label_raises(self, t):
        with pytest.raises(ValueError):
            t.transform(DataPoint(features={}, metadata=Metadata(split="train")))

    def test_unknown_label_raises(self, t):
        with pytest.raises(ValueError):
            t.transform(_point("weird"))


@pytest.fixture
def teacher_t():
    return TeacherVerdictTransformer()


class TestTeacherVerdict:
    def test_teacher_agrees_and_confident_keeps(self, teacher_t):
        teacher = TeacherVerdict(label=Labels.TRUE, confidence=0.9, evidence_sufficient=True)
        out = teacher_t.transform(_point("true", teacher=teacher))

        assert len(out) == 1
        assert out[0].metadata.messages is not None
        assert out[0].metadata.messages[2].content == '{"verdict": true}'

    def test_teacher_disagrees_drops(self, teacher_t):
        teacher = TeacherVerdict(label=Labels.FALSE, confidence=0.9, evidence_sufficient=True)
        assert teacher_t.transform(_point("true", teacher=teacher)) == []

    def test_teacher_low_confidence_drops(self, teacher_t):
        teacher = TeacherVerdict(label=Labels.TRUE, confidence=0.5, evidence_sufficient=True)
        assert teacher_t.transform(_point("true", teacher=teacher)) == []

    def test_teacher_insufficient_drops(self, teacher_t):
        teacher = TeacherVerdict(label=Labels.TRUE, confidence=0.9, evidence_sufficient=False)
        assert teacher_t.transform(_point("true", teacher=teacher)) == []

    def test_no_teacher_drops(self, teacher_t):
        assert teacher_t.transform(_point("true")) == []

    def test_half_true_dropped(self, teacher_t):
        teacher = TeacherVerdict(label=Labels.TRUE, confidence=0.9, evidence_sufficient=True)
        assert teacher_t.transform(_point(Labels.HALF_TRUE.value, teacher=teacher)) == []
