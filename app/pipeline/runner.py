"""
Pipeline runner module for executing complete data processing pipelines.
"""

from time import sleep

from tqdm import tqdm

from app.pipeline.adapters import Adapter, NoopAdapter
from app.pipeline.base import Pipeline
from app.pipeline.destinations.base import Destination
from app.pipeline.functions import chunk
from app.pipeline.samplers import StratifiedSampler
from app.pipeline.sources.base import Source
from app.schemas import Document


class PipelineRunner:
    """
    Runner for executing a complete pipeline from source to destination.

    Connects a source, an optional sampler, an adapter, a pipeline, and a destination
    into a data processing workflow.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        destination: Destination[Document],
        batch_size: int = 10,
        source: Source | None = None,
        adapter: Adapter | None = None,
        sampler: StratifiedSampler | None = None,
        batch_wait: float = 0.0,
    ) -> None:
        """Wire pipeline components; defaults adapter to NoopAdapter when omitted."""
        self.source = source
        self.pipeline = pipeline
        self.destination = destination
        self.batch_size = batch_size
        self.adapter = adapter if adapter else NoopAdapter()
        self.sampler = sampler
        self.batch_wait = batch_wait

    def run(self) -> int:
        """
        Run the complete pipeline.

        With a sampler, processed docs are accumulated and ingested only after sampling
        (samplers need the full stream). Without a sampler, docs are ingested per batch,
        so nothing accumulates in memory.

        :return: Number of items ingested
        """
        all_docs: list[Document] = []
        processed_count = 0
        with tqdm(desc="Processing") as bar:
            for batch in chunk(iter(self.source or []), batch_size=self.batch_size):
                if not batch:
                    break
                documents = self.pipeline.process([self.adapter.adapt(item) for item in batch])
                if self.sampler:
                    all_docs.extend(documents)
                else:
                    for doc in documents:
                        self.destination.ingest(doc)
                    processed_count += len(documents)
                bar.update()
                bar.set_postfix_str(f"{processed_count + len(all_docs)} docs")
                sleep(self.batch_wait)

        if self.sampler:
            for doc in self.sampler.sample(all_docs):
                self.destination.ingest(doc)
                processed_count += 1

        return processed_count
