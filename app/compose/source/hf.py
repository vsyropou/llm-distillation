from itertools import chain, islice
from pathlib import Path
from typing import Any, ClassVar

from datasets import load_dataset
from pydantic import Field, FilePath

from app.compose.source.interface import ISource
from app.schemas import DataPoint


class HuggingFace(ISource):
    """
    Source for reading rows from a CSV file.

    Yields each row as a dict keyed by header column names.
    """

    name: ClassVar[str] = "huggingface"
    description: ClassVar[str] = "Source for reading rows from a huggingface dataset"

    dataset: str | None = Field(None, description="Dataset reference e.g.: nvidia/Nemotron-Personas-Germany")
    path: FilePath | None = Field(None, description="Huggingface dataset path on disk")
    streaming: bool = Field(True, description="Stream the data or load it in memory")
    batch_size: int = Field(1000, description="Rows per batch yielded from the source")
    max_rows: int | None = Field(None, description="Cap on total rows pulled (dev/debug)")

    def __iter__(self) -> Any:
        """Yield hf dataset rows."""

        if self.path is not None and (path := Path(self.path).exists()):
            ds = load_dataset(str(path), streaming=self.streaming)
        elif (name := self.dataset) is not None:
            ds = load_dataset(name, streaming=self.streaming)
        else:
            raise FileNotFoundError()

        rows = islice(
            chain.from_iterable(
                ({"features": x, "metadata": {"split": name}} for x in split)
                for name, split in ds.items()
            ),
            self.max_rows,
        )

        it = iter(rows)
        while chunk := list(islice(it, self.batch_size)):
            yield [DataPoint.model_validate(r) for r in chunk]
