"""Tests for VerdictPromptTransformer."""

import pytest

from app.pipeline.transformers.verdict import FALSE, SYSTEM_PROMPT, TRUTH, VerdictPromptTransformer
from app.schemas import Document


class TestVerdictPrompt:
    @pytest.mark.parametrize(
        "label,expected", [(x, "true") for x in sorted(TRUTH)] + [(x, "false") for x in sorted(FALSE)]
    )
    def test_label_to_verdict(self, label, expected):
        ## GIVEN: a document with the given Label
        t = VerdictPromptTransformer()
        doc = Document(source="stmt", metadata={"Label": label})

        ## WHEN: transform is run
        out = t.transform(doc)

        ## THEN: messages[0] is the system prompt, messages[2] carries the binary verdict
        assert out[0].messages[0]["role"] == "system"
        assert out[0].messages[0]["content"] == SYSTEM_PROMPT
        assert out[0].messages[2]["role"] == "assistant"
        assert out[0].messages[2]["content"] == expected

    def test_missing_label_raises(self):
        ## GIVEN: a document without a Label
        t = VerdictPromptTransformer()
        doc = Document(source="x", metadata={})

        ## WHEN: transform is run
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="Missing label"):
            t.transform(doc)

    def test_unknown_label_raises(self):
        ## GIVEN: a document with an unrecognized Label
        t = VerdictPromptTransformer()
        doc = Document(source="x", metadata={"Label": "weird"})

        ## WHEN: transform is run
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="Unknown label"):
            t.transform(doc)
