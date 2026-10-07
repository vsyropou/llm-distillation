"""Tests for VerdictTransformer."""

import pytest

from app.pipeline.transformers.verdict import SYSTEM_PROMPT, VerdictTransformer
from app.schemas import Document
from app.types import Labels

TRUTHY = [Labels.TRUE, Labels.MOSTLY_TRUE]
FALSY = [Labels.BARELY_TRUE, Labels.FALSE, Labels.EXTREMELY_FALSE]


@pytest.fixture
def t():
    return VerdictTransformer()


class TestVerdictPrompt:
    @pytest.mark.parametrize("label", TRUTHY)
    def test_truthy_label_yields_true_assistant(self, t, label):
        ## GIVEN: a document with a truthy Label
        doc = Document(source="stmt", metadata={"Label": label})

        ## WHEN: transform runs
        out = t.transform(doc)

        ## THEN: assistant message carries "true"
        assert out[0].messages[0]["role"] == "system"
        assert out[0].messages[0]["content"] == SYSTEM_PROMPT
        assert out[0].messages[2]["role"] == "assistant"
        assert out[0].messages[2]["content"] == "true"

    @pytest.mark.parametrize("label", FALSY)
    def test_falsy_label_yields_false_assistant(self, t, label):
        ## GIVEN: a document with a falsy Label
        doc = Document(source="stmt", metadata={"Label": label})

        ## WHEN: transform runs
        out = t.transform(doc)

        ## THEN: assistant message carries "false"
        assert out[0].messages[2]["content"] == "false"

    def test_missing_label_raises(self, t):
        ## GIVEN: a document without a Label
        doc = Document(source="x", metadata={})

        ## WHEN/THEN: transform raises ValueError
        with pytest.raises(ValueError):
            t.transform(doc)

    def test_unknown_label_raises(self, t):
        ## GIVEN: a document with an unrecognized Label
        doc = Document(source="x", metadata={"Label": "weird"})

        ## WHEN/THEN: transform raises ValueError
        with pytest.raises(ValueError):
            t.transform(doc)
