"""Tests for pipeline YAML config + factories."""

from pathlib import Path

import pytest

from app.pipeline.adapters import DocumentPassthroughAdapter, FieldExtractorDocumentAdapter, NoopAdapter
from app.pipeline.base import Pipeline
from app.pipeline.config import (
    AdapterConfig,
    DestinationConfig,
    PipelineConfig,
    SourceConfig,
    TransformerConfig,
    create_adapter_from_config,
    create_pipeline_from_config,
    load_pipeline_config,
)
from app.pipeline.destinations.io import FileDestination
from app.pipeline.sources.jsonl import JSONLSource


class TestLoadPipelineConfig:
    def test_missing_file(self, tmp_path: Path):
        ## WHEN: the config path does not exist
        ## THEN: raises FileNotFoundError
        with pytest.raises(FileNotFoundError):
            load_pipeline_config(tmp_path / "nope.yaml")

    def test_loads(self, tmp_path: Path):
        ## GIVEN: a YAML file with source/transformers/destination
        cfg_file = tmp_path / "p.yaml"
        cfg_file.write_text(
            "name: t\n"
            "source: {type: jsonl, params: {file_path: data.jsonl}}\n"
            "transformers: []\n"
            "destination: {type: file, params: {filename: '-'}}\n"
        )

        ## WHEN: load_pipeline_config is called
        cfg = load_pipeline_config(cfg_file)

        ## THEN: name and source type are read
        assert cfg.name == "t"
        assert cfg.source is not None and cfg.source.type == "jsonl"

    def test_extra_keys_rejected(self, tmp_path: Path):
        ## GIVEN: a YAML file with a bogus extra key
        cfg_file = tmp_path / "p.yaml"
        cfg_file.write_text("name: t\nbogus: x\ntransformers: []\ndestination: {type: file, params: {filename: '-'}}\n")

        ## WHEN / THEN: load raises ValueError
        with pytest.raises(ValueError):
            load_pipeline_config(cfg_file)


class TestCreateAdapter:
    def test_none_returns_noop(self):
        ## WHEN: AdapterConfig is None
        ## THEN: a NoopAdapter is returned
        assert isinstance(create_adapter_from_config(None), NoopAdapter)

    def test_builds_named_adapter(self):
        ## WHEN: a 'field' AdapterConfig is built
        adapter = create_adapter_from_config(AdapterConfig(type="field", params={"field": "content"}))

        ## THEN: it is a FieldExtractorDocumentAdapter
        assert isinstance(adapter, FieldExtractorDocumentAdapter)

    def test_unknown_type(self):
        ## WHEN: the adapter type is unknown
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="Unknown type"):
            create_adapter_from_config(AdapterConfig(type="nope", params={}))


class TestCreatePipeline:
    def test_missing_source_allowed(self):
        ## GIVEN: a config without a source
        cfg = PipelineConfig(
            name="x",
            source=None,
            transformers=[],
            destination=DestinationConfig(type="file", params={"filename": "-"}),
        )

        ## WHEN: create_pipeline_from_config is called
        source, pipeline, destination, adapter, sampler = create_pipeline_from_config(cfg)

        ## THEN: source and sampler are None, pipeline/destination/adapter are built
        assert source is None
        assert isinstance(pipeline, Pipeline)
        assert isinstance(destination, FileDestination)
        assert isinstance(adapter, NoopAdapter)
        assert sampler is None

    def test_full_with_transformers_and_adapter(self, tmp_path: Path):
        ## GIVEN: a config with JSONL source, one transformer, and a field adapter
        data = tmp_path / "data.jsonl"
        data.write_text('{"content": "x"}\n')
        cfg = PipelineConfig(
            name="x",
            source=SourceConfig(type="jsonl", params={"file_path": str(data)}),
            transformers=[TransformerConfig(type="remove_unicode", params={})],
            destination=DestinationConfig(type="file", params={"filename": "-"}),
            adapter=AdapterConfig(type="field", params={"field": "content"}),
        )

        ## WHEN: create_pipeline_from_config is called
        source, pipeline, destination, adapter, sampler = create_pipeline_from_config(cfg)

        ## THEN: the right concrete types are returned
        assert isinstance(source, JSONLSource)
        assert len(pipeline) == 1
        assert isinstance(adapter, FieldExtractorDocumentAdapter)

    def test_document_adapter(self):
        ## WHEN: a 'document' AdapterConfig is built
        adapter = create_adapter_from_config(AdapterConfig(type="document", params={}))

        ## THEN: it is a DocumentPassthroughAdapter
        assert isinstance(adapter, DocumentPassthroughAdapter)
