"""Tests for cleaning transformers."""

from app.pipeline.transformers.cleaning import (
    BucketizeTransformer,
    DeduplicateTransformer,
    DropNullsTransformer,
    FilterMetadataTransformer,
    RemoveUnicodeTransformer,
    SplitMetadataTransformer,
    TextNormalizationTransformer,
)
from app.schemas import Document, MetadataField


class TestRemoveUnicode:
    def test_normalize_nfkd(self):
        ## GIVEN: a document with accented characters
        doc = Document(source="café naïve", metadata={"k": 1})

        ## WHEN: transform is run in default (normalize) mode
        out = RemoveUnicodeTransformer().transform(doc)

        ## THEN: accents are stripped, metadata preserved
        assert out[0].source == "cafe naive"
        assert out[0].metadata == {"k": 1}

    def test_remove_mode(self):
        ## GIVEN: a document with non-ASCII characters
        doc = Document(source="a€b中c")

        ## WHEN: transform is run with mode='remove'
        out = RemoveUnicodeTransformer(mode="remove").transform(doc)

        ## THEN: only ASCII chars survive
        assert out[0].source == "abc"


class TestTextNormalization:
    def test_whitespace_and_punctuation(self):
        ## GIVEN: text with extra whitespace and repeated punctuation
        doc = Document(source="hello   world... how??  are!!  you")

        ## WHEN: transform is run
        out = TextNormalizationTransformer().transform(doc)

        ## THEN: whitespace is collapsed and punctuation deduped
        assert out[0].source == "hello world. how? are! you"

    def test_unify_quotes_and_dashes(self):
        ## GIVEN: text with curly quotes, em/en dashes, and ellipsis
        doc = Document(source="‘a’ “b” — dash – dash…")

        ## WHEN: transform is run
        out = TextNormalizationTransformer().transform(doc)

        ## THEN: quotes, dashes, and ellipsis are unified to ASCII
        assert "'" in out[0].source
        assert '"' in out[0].source
        assert "-" in out[0].source
        assert "..." in out[0].source


class TestSplitMetadata:
    def test_splits_by_delimiter_to_sorted_list(self):
        ## GIVEN: a document whose 'subjects' field is '$'-joined
        doc = Document(source="x", metadata={"subjects": "b$a$ c "})

        ## WHEN: transform is run on 'subjects'
        out = SplitMetadataTransformer(field="subjects").transform(doc)

        ## THEN: value becomes a sorted list of tokens
        assert out[0].metadata["subjects"] == ["a", "b", "c"]

    def test_non_string_value_left_as_is(self):
        ## GIVEN: a non-string metadata value
        doc = Document(source="x", metadata={"k": 5})

        ## WHEN: transform is run
        out = SplitMetadataTransformer(field="k").transform(doc)

        ## THEN: the value is untouched
        assert out[0].metadata["k"] == 5


class TestDropNulls:
    def test_drops_empty_source(self):
        ## WHEN: source is whitespace-only
        ## THEN: the document is dropped
        assert DropNullsTransformer().transform(Document(source="  ")) == []

    def test_drops_null_field(self):
        ## GIVEN: a transformer watching the 'Label' field
        t = DropNullsTransformer(fields=["Label"])

        ## WHEN / THEN: null Label drops the document
        assert t.transform(Document(source="x", metadata={"Label": None})) == []

    def test_keeps_when_all_present(self):
        ## GIVEN: a document with a present Label
        doc = Document(source="x", metadata={"Label": "true"})

        ## WHEN / THEN: transform keeps the document
        assert DropNullsTransformer(fields=["Label"]).transform(doc) == [doc]


class TestDeduplicate:
    def test_drops_repeat_source_and_speaker(self):
        ## GIVEN: a document that repeats
        t = DeduplicateTransformer()
        doc = Document(source="x", metadata={"speaker_name": "A"})

        ## WHEN / THEN: first occurrence kept, duplicate dropped
        assert t.transform(doc) == [doc]
        assert t.transform(doc) == []

    def test_different_speaker_not_dropped(self):
        ## GIVEN: two documents with same source but different speakers
        t = DeduplicateTransformer()
        a = Document(source="x", metadata={"speaker_name": "A"})
        b = Document(source="x", metadata={"speaker_name": "B"})

        ## WHEN / THEN: both kept (speaker is part of the dedupe key)
        assert t.transform(a) == [a]
        assert t.transform(b) == [b]


class TestBucketize:
    def test_maps_in_mapping(self):
        ## GIVEN: a bucketizer with a true->T, false->F mapping
        t = BucketizeTransformer(field="Label", mapping={"true": "T", "false": "F"})
        doc = Document(source="x", metadata={"Label": "true"})

        ## WHEN / THEN: the value is mapped
        assert t.transform(doc)[0].metadata["Label"] == "T"

    def test_falls_to_other(self):
        ## GIVEN: a value not present in the mapping
        t = BucketizeTransformer(field="Label", mapping={"true": "T"})
        doc = Document(source="x", metadata={"Label": "weird"})

        ## WHEN / THEN: it falls into the 'other' bucket
        assert t.transform(doc)[0].metadata["Label"] == "other"

    def test_null_bucket_for_empty(self):
        ## GIVEN: a whitespace-only value
        t = BucketizeTransformer(field="Label", mapping={})
        doc = Document(source="x", metadata={"Label": "  "})

        ## WHEN / THEN: it falls into the null bucket ('none')
        assert t.transform(doc)[0].metadata["Label"] == "none"


class TestFilterMetadata:
    def test_keeps_only_listed_fields_with_defaults(self):
        ## GIVEN: a filter that whitelists field 'a'
        t = FilterMetadataTransformer(metadata=[MetadataField(field="a", default_value="x")])
        doc = Document(source="x", metadata={"a": "kept", "b": "drop"})

        ## WHEN: transform is run
        out = t.transform(doc)

        ## THEN: only 'a' survives
        assert out[0].metadata == {"a": "kept"}

    def test_empty_string_uses_default(self):
        ## GIVEN: a filter with default 'DEF' on field 'a'
        t = FilterMetadataTransformer(metadata=[MetadataField(field="a", default_value="DEF")])
        doc = Document(source="x", metadata={"a": "  "})

        ## WHEN / THEN: a whitespace value falls back to the default
        assert t.transform(doc)[0].metadata["a"] == "DEF"
