"""Tests for VerdictTransformer."""

import pytest

from app.pipeline.transformers.verdict import SYSTEM_PROMPT, VerdictTransformer
from app.schemas import Document

TRUTHY = {"true", "mostly-true", "half-true"}
FALSY = {"false", "barely-true", "pants-fire"}


@pytest.fixture
def t():
    return VerdictTransformer(truthy=TRUTHY, falsy=FALSY)


class TestVerdictPrompt:
    @pytest.mark.parametrize("label", sorted(TRUTHY))
    def test_truthy_label_yields_true_assistant(self, t, label):
        out = t.transform(Document(source="stmt", metadata={"Label": label}))
        assert out[0].messages[0]["role"] == "system"
        assert out[0].messages[0]["content"] == SYSTEM_PROMPT
        assert out[0].messages[2]["role"] == "assistant"
        assert out[0].messages[2]["content"] == "true"

    @pytest.mark.parametrize("label", sorted(FALSY))
    def test_falsy_label_yields_false_assistant(self, t, label):
        out = t.transform(Document(source="stmt", metadata={"Label": label}))
        assert out[0].messages[2]["content"] == "false"

    def test_missing_label_keeps_doc_with_false_assistant(self, t):
        out = t.transform(Document(source="x", metadata={}))
        assert out[0].messages[2]["content"] == "false"

    def test_unknown_label_keeps_doc_with_false_assistant(self, t):
        out = t.transform(Document(source="x", metadata={"Label": "weird"}))
        assert out[0].messages[2]["content"] == "false"
