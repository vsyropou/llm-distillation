"""Tests for FilterTransformer."""

from app.pipeline.transformers.filter import FilterTransformer
from app.schemas import Document


class TestFilter:
    def test_default_keeps_non_matching(self):
        ## GIVEN: a filter targeting 'Label' == 'true', and one non-matching + one matching doc
        t = FilterTransformer(field="Label", value="true")
        keep = Document(source="x", metadata={"Label": "false"})
        drop = Document(source="x", metadata={"Label": "true"})

        ## WHEN / THEN: non-matching kept, matching dropped
        assert t.transform(keep) == [keep]
        assert t.transform(drop) == []

    def test_eq_true_keeps_matching(self):
        ## GIVEN: a filter with eq=True (inverts semantics)
        t = FilterTransformer(field="Label", value="true", eq=True)
        doc = Document(source="x", metadata={"Label": "true"})

        ## WHEN / THEN: the matching doc is kept
        assert t.transform(doc) == [doc]

    def test_top_level_attr_resolves_before_metadata(self):
        ## GIVEN: a filter on the top-level 'split' attribute
        t = FilterTransformer(field="split", value="train", eq=True)
        doc = Document(source="x", split="train")

        ## WHEN / THEN: the attribute match keeps the doc
        assert t.transform(doc) == [doc]
