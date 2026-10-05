"""Tests for adapters."""

from typing import Any

import pytest

from app.pipeline.adapters import DocumentPassthroughAdapter, FieldExtractorDocumentAdapter, NoopAdapter
from app.schemas import Document


class TestNoopAdapter:
    def test_stringifies_item_to_source(self):
        ## GIVEN: an arbitrary dict item
        item = {"a": 1}

        ## WHEN: adapt is called
        doc = NoopAdapter().adapt(item)

        ## THEN: source is the stringified item, metadata empty
        assert doc.source == str(item)
        assert doc.metadata == {}


class TestDocumentPassthroughAdapter:
    def test_ok(self):
        ## GIVEN: a fully populated document dict
        item = {"source": "x", "metadata": {"k": 1}, "messages": [{"role": "user", "content": "y"}], "split": "train"}

        ## WHEN: adapt is called
        doc = DocumentPassthroughAdapter().adapt(item)

        ## THEN: all fields carry through
        assert doc == Document(
            source="x", metadata={"k": 1}, messages=[{"role": "user", "content": "y"}], split="train"
        )

    def test_defaults(self):
        ## WHEN: only source is provided
        doc = DocumentPassthroughAdapter().adapt({"source": "x"})

        ## THEN: optional fields use defaults
        assert doc.metadata == {}
        assert doc.messages is None
        assert doc.split is None

    def test_missing_source_raises(self):
        ## WHEN: the 'source' key is missing
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="must be a dict with a 'source' key"):
            DocumentPassthroughAdapter().adapt({"other": "x"})


class TestFieldExtractorDocumentAdapter:
    def test_valid_input(self):
        ## GIVEN: an adapter on field 'content' and an item with that field
        adapter = FieldExtractorDocumentAdapter(field="content")
        input_data: dict[str, Any] = {"content": "the content", "id": 1}

        ## WHEN: adapt is called
        result = adapter.adapt(input_data)

        ## THEN: source is the extracted field, full dict becomes metadata
        assert result.source == "the content"
        assert result.metadata == input_data

    def test_missing_field(self):
        ## WHEN: the required field is absent
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="Required field 'content' is missing"):
            FieldExtractorDocumentAdapter(field="content").adapt({"other": "x"})

    def test_null_no_default(self):
        ## WHEN: the field value is null and no default is configured
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="null value and no default"):
            FieldExtractorDocumentAdapter(field="content").adapt({"content": None})

    def test_null_with_default(self):
        ## WHEN: the field is null but a default is provided
        doc = FieldExtractorDocumentAdapter(field="content", default_value="DEF").adapt({"content": None})

        ## THEN: source falls back to the default
        assert doc.source == "DEF"

    def test_whitespace_with_default(self):
        ## WHEN: the field is whitespace-only with a default provided
        doc = FieldExtractorDocumentAdapter(field="content", default_value="DEF").adapt({"content": "  "})

        ## THEN: source falls back to the default
        assert doc.source == "DEF"

    def test_non_dict(self):
        ## WHEN: input is not a dict
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="Input is not a dict"):
            FieldExtractorDocumentAdapter(field="content").adapt("nope")
