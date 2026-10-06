"""Tests for PipelineRunner."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.pipeline.adapters import FieldExtractorDocumentAdapter, NoopAdapter
from app.pipeline.base import Pipeline
from app.pipeline.destinations.base import Destination
from app.pipeline.runner import PipelineRunner
from app.pipeline.sources.base import Source
from app.schemas import Document
from app.types import DataItem


class MockSource(Source):
    items: list[dict[str, Any]] = []
    iter_called: bool = False

    def __iter__(self) -> Iterator[DataItem]:
        self.iter_called = True
        yield from self.items


class MockDestination(Destination[Document]):
    ingested_items: list[Document] = []

    def ingest(self, item: Document) -> None:
        self.ingested_items.append(item)


class TestPipelineRunner:
    def test_default_adapter_and_batch_size(self):
        ## WHEN: the runner is built without explicit adapter/batch_size
        runner = PipelineRunner(source=MockSource(), pipeline=MagicMock(spec=Pipeline), destination=MockDestination())

        ## THEN: defaults are NoopAdapter, batch_size 10, no sampler
        assert runner.batch_size == 10
        assert isinstance(runner.adapter, NoopAdapter)
        assert runner.sampler is None

    def test_run_empty_source(self):
        ## GIVEN: an empty source, a mocked pipeline, and a destination
        source = MockSource()
        pipeline = MagicMock(spec=Pipeline)
        destination = MockDestination()

        ## WHEN: run is executed
        result = PipelineRunner(source=source, pipeline=pipeline, destination=destination).run()

        ## THEN: zero items processed, source was iterated, pipeline not invoked
        assert result == 0
        assert source.iter_called
        assert not pipeline.process.called
        assert not destination.ingested_items

    def test_run_noop_adapter(self):
        ## GIVEN: a source with two items and a pipeline returning two Documents
        items = [{"id": 1}, {"id": 2}]
        source = MockSource(items=items)
        pipeline = MagicMock(spec=Pipeline)
        pipeline.process.return_value = [Document(source="t1"), Document(source="t2")]
        destination = MockDestination()

        ## WHEN: run is executed with the default NoopAdapter
        result = PipelineRunner(source=source, pipeline=pipeline, destination=destination).run()

        ## THEN: both items flow through; NoopAdapter stringifies each item as source
        assert result == 2
        pipeline.process.assert_called_once()
        passed = pipeline.process.call_args[0][0]
        assert passed[0].source == str(items[0])
        assert [d.source for d in destination.ingested_items] == ["t1", "t2"]

    def test_run_field_adapter(self):
        ## GIVEN: a source with items carrying a 'content' field and a field adapter
        items = [{"id": 1, "content": "c1"}, {"id": 2, "content": "c2"}]
        source = MockSource(items=items)
        pipeline = MagicMock(spec=Pipeline)
        pipeline.process.return_value = [Document(source="t1"), Document(source="t2")]
        destination = MockDestination()

        ## WHEN: run is executed with FieldExtractorDocumentAdapter on 'content'
        result = PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=destination,
            adapter=FieldExtractorDocumentAdapter(field="content"),
        ).run()

        ## THEN: the extracted field becomes the source, full item is metadata
        assert result == 2
        passed = pipeline.process.call_args[0][0]
        assert passed[0].source == "c1"
        assert passed[0].metadata == items[0]

    def test_field_adapter_missing_field_raises(self):
        ## GIVEN: a source whose first item lacks the required field
        source = MockSource(items=[{"wrong": "x"}, {"content": "c"}])
        pipeline = MagicMock(spec=Pipeline)
        destination = MockDestination()
        runner = PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=destination,
            adapter=FieldExtractorDocumentAdapter(field="content"),
        )

        ## WHEN: run is executed
        with pytest.raises(ValueError, match="Required field 'content' is missing"):
            runner.run()

        ## THEN: pipeline never runs and nothing is ingested
        assert not pipeline.process.called
        assert not destination.ingested_items

    def test_field_adapter_with_default(self):
        ## GIVEN: items where one 'content' is null, adapter with default 'DEF'
        items = [{"id": 1, "content": None}, {"id": 2, "content": "c2"}]
        source = MockSource(items=items)
        pipeline = MagicMock(spec=Pipeline)
        pipeline.process.return_value = [Document(source="t1"), Document(source="t2")]

        ## WHEN: run is executed
        PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=MockDestination(),
            adapter=FieldExtractorDocumentAdapter(field="content", default_value="DEF"),
        ).run()

        ## THEN: null field falls back to the default
        passed = pipeline.process.call_args[0][0]
        assert passed[0].source == "DEF"
        assert passed[1].source == "c2"

    def test_multiple_batches(self):
        ## GIVEN: 25 items and a pipeline that tags each doc with an index
        items = [{"id": i, "content": f"c{i}"} for i in range(25)]
        source = MockSource(items=items)
        pipeline = MagicMock(spec=Pipeline)
        pipeline.process.side_effect = lambda docs: [Document(source=f"t{i}") for i, _ in enumerate(docs)]

        ## WHEN: run is executed with batch_size 10
        result = PipelineRunner(
            source=source,
            pipeline=pipeline,
            destination=MockDestination(),
            adapter=FieldExtractorDocumentAdapter(field="content"),
            batch_size=10,
        ).run()

        ## THEN: 25 processed in three chunked batches of [10, 10, 5]
        assert result == 25
        assert pipeline.process.call_count == 3
        assert [len(c[0][0]) for c in pipeline.process.call_args_list] == [10, 10, 5]

    def test_run_with_sampler_buffers_then_ingests(self):
        ## GIVEN: a source, a pipeline, and a sampler that keeps only even-indexed docs
        source = MockSource(items=[{"id": i} for i in range(6)])
        pipeline = MagicMock(spec=Pipeline)
        pipeline.process.side_effect = lambda docs: [Document(source=d.source) for d in docs]
        destination = MockDestination()
        sampler = MagicMock()
        sampler.sample.side_effect = lambda docs: docs[::2]

        ## WHEN: run is executed with the sampler
        result = PipelineRunner(
            source=source, pipeline=pipeline, destination=destination, sampler=sampler
        ).run()

        ## THEN: the sampler saw the full processed stream, only sampled docs were ingested
        assert result == 3
        assert len(sampler.sample.call_args[0][0]) == 6
        assert [d.source for d in destination.ingested_items] == [str({"id": i}) for i in (0, 2, 4)]
