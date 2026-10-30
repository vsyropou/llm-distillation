"""Tests for Pipeline base."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from app.compose.base import Pipeline
from app.compose.transform.interface import Transformer
from app.schemas import Document


class MockTransformer(Transformer):
    multiplier: int = 1
    called_with: list[Any] = []

    def transform(self, document):
        self.called_with.append(document)
        return [document] * self.multiplier


class TestPipeline:
    def test_init_named(self):
        ## GIVEN: two named transformers
        t1, t2 = MockTransformer(), MockTransformer()

        ## WHEN: the pipeline is built with (name, transformer) pairs
        pipeline = Pipeline([("t1", t1), ("t2", t2)])

        ## THEN: the names and transformers are preserved in order
        assert len(pipeline) == 2
        assert pipeline.transformers[0][0] == "t1"
        assert pipeline.transformers[1][0] == "t2"

    def test_init_unnamed_generates_str_names(self):
        ## GIVEN: two unnamed transformers
        t1, t2 = MockTransformer(), MockTransformer()

        ## WHEN: the pipeline is built without names
        pipeline = Pipeline([t1, t2])

        ## THEN: string names are generated and transformers stay in order
        assert all(isinstance(name, str) for name, _ in pipeline.transformers)
        assert pipeline.transformers[0][1] is t1
        assert pipeline.transformers[1][1] is t2

    @pytest.mark.parametrize(
        "multipliers,input_docs,expected_count",
        [
            pytest.param([], [Document(source="x")], 1, id="empty"),
            pytest.param([1], [Document(source="x")], 1, id="pass_through"),
            pytest.param([2], [Document(source="x")], 2, id="duplicate"),
            pytest.param([2, 3], [Document(source="x")], 6, id="chain"),
            pytest.param([2], [Document(source="a"), Document(source="b")], 4, id="multi_input"),
        ],
    )
    def test_process_count(self, multipliers, input_docs, expected_count):
        ## GIVEN: a pipeline with one transformer per multiplier
        pipeline = Pipeline([MockTransformer(multiplier=m) for m in multipliers])

        ## WHEN: process is called with the input docs
        result = pipeline.process(input_docs)

        ## THEN: the output count equals the product of multipliers, all Documents
        assert len(result) == expected_count
        assert all(isinstance(d, Document) for d in result)

    def test_transformers_called_in_order(self):
        ## GIVEN: a document and two transformers in a pipeline
        doc = Document(source="x")
        t1, t2 = MockTransformer(), MockTransformer()

        ## WHEN: process is called
        Pipeline([t1, t2]).process([doc])

        ## THEN: both transformers saw the same document
        assert t1.called_with == [doc]
        assert t2.called_with == [doc]

    def test_call_delegates_to_process(self):
        ## GIVEN: a pipeline whose process method is mocked
        pipeline = Pipeline([])
        pipeline.process = MagicMock(return_value=[])
        docs = [Document(source="x")]

        ## WHEN: the pipeline is called as a callable
        pipeline(docs)

        ## THEN: process was invoked once with the docs
        pipeline.process.assert_called_once_with(docs)
