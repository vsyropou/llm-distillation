"""
Pipeline runner module for executing complete data processing pipelines.
"""

from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from time import sleep
from typing import Any, Self, cast

import yaml
from pydantic import BaseModel, Field
from tqdm import tqdm

from app.compose import get_registry
from app.compose.sampler.interface import ISampler
from app.compose.sink.interface import ISink
from app.compose.source.interface import ISource
from app.compose.transform.interface import ITransformer
from app.schemas import DataPoint

REGISTRY = get_registry()


class BaseConfig(BaseModel):
    """Base config for pipeline components."""

    class Config:
        extra = "forbid"

    type: str = Field(..., description="The name of the source.")
    params: dict[str, Any] = Field(default_factory=dict, description="Parameters to initialize the source.")


class PipelineConfig(BaseModel):
    """Base config for a pipeline."""

    class Config:
        extra = "forbid"

    name: str = Field(description="Pipeline name")
    source: BaseConfig = Field(description="Source configuration")
    transformers: list[BaseConfig] = Field(default_factory=list, description="Transformers configuration")
    sampler: BaseConfig | None = Field(None, description="Optional sampler configuration")
    sink: BaseConfig = Field(description="Sink configuration")


def create_component_from_config(
    config: BaseConfig,
) -> ISource | ISink | ITransformer | ISampler:
    """Create a pipeline component from its configuration."""

    if config.type not in REGISTRY:
        raise ValueError(f"Unknown type: {config.type}. Available types: {list(REGISTRY.keys())}")

    obj_class = REGISTRY[config.type]
    instance = obj_class(**config.params)

    return instance


class Pipeline:
    """A pipeline running object."""

    def __init__(
        self,
        source: ISource,
        sink: ISink,
        transformers: list[ITransformer],
        sampler: ISampler | None = None,
    ) -> None:
        self.source = source
        self.sink = sink
        self.transformers = transformers
        self.sampler = sampler

    @classmethod
    def from_yaml(cls, path: str | Path) -> tuple[str, Self]:
        """Create a pipeline from a configuration."""
        if isinstance(path, str | Path):
            if not Path(path).exists():
                raise FileNotFoundError(f"Configuration file not found: {path}")

            with open(path, encoding="utf-8") as f:
                yml = yaml.safe_load(f)

        config = PipelineConfig.model_validate(yml, strict=True)
        name = config.name
        pipeline = cls(
            source=cast(ISource, create_component_from_config(config.source)),
            transformers=cast(list[ITransformer], [create_component_from_config(cnf) for cnf in config.transformers]),
            sampler=cast(ISampler, create_component_from_config(config.sampler)) if config.sampler else None,
            sink=cast(ISink, create_component_from_config(config.sink)),
        )

        return name, pipeline

    def _process(self, p: Iterable[DataPoint]) -> list[DataPoint]:
        """Process documents through all transformers in the pipeline."""

        points = list(p)

        for transformer in self.transformers:
            points = list(chain.from_iterable(transformer(x) for x in points))

        return points

    def run(
        self,
        batch_wait: float = 0.0,
    ) -> int:
        """
        Run the complete pipeline.

        Without a sampler, processed docs are ingested per batch (nothing accumulates).
        With a sampler, processed docs accumulate in memory so the sampler can tag
        them with a split, then they all stream through the sink at the end.

        :return: Number of items ingested
        """
        processed_count = 0
        accumulate: list[DataPoint] = []

        with tqdm(desc="Processing") as bar:
            for batch in self.source:
                if not batch:
                    break
                processed = self._process(batch)
                processed_count += len(processed)

                if self.sampler is None:
                    for p in processed:
                        self.sink.ingest(p)
                else:  # TODO: not scalable to save in memory
                    accumulate.extend(processed)

                bar.update()
                bar.set_postfix_str(f"{processed_count} docs")
                sleep(batch_wait)

        if self.sampler is not None:
            for p in self.sampler.sample(accumulate):
                self.sink.ingest(p)

        return processed_count
