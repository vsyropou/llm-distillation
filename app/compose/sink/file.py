import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, PrivateAttr

from app.compose.sink.interface import ISink
from app.schemas import DataPoint

log = logging.getLogger(__file__)


class FileSink(ISink):
    """
    Destination for writing items to a file.
    """

    name: ClassVar[str] = "file"
    description: ClassVar[str] = "Append to target file. Uses - for stdout (standard POSIX convention)."

    """Parameters for file destination"""

    filename: str = Field(description="The file to write to.")
    as_json: bool = Field(
        default=False, description="Whether to convert items to JSON before writing them to target file."
    )
    skip_existing: bool = Field(
        default=False,
        description="Load the target file once and skip items already written, so re-runs only append new items.",
    )

    _written: set[str] = PrivateAttr(default_factory=set)

    def __init__(self, **kwargs: Any) -> None:
        """Create parent dirs and preload already-written lines when skip_existing is set."""
        super().__init__(**kwargs)
        if self.filename != "-":
            path = Path(self.filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.skip_existing and path.exists():
                self._written = {line for line in path.read_text(encoding="utf-8").splitlines() if line}

    def _as_json(self, p: DataPoint) -> str:
        """Serialize a BaseModel via model_dump_json, anything else via json.dumps."""
        if isinstance(p, BaseModel):
            return p.model_dump_json(exclude_none=True)

        return json.dumps(p)

    def ingest(self, p: list[DataPoint]) -> None:
        """Append the item to the file (or stdout for '-'), skipping duplicates."""

        item_str = self._as_json(p) if self.as_json else str(p)

        if item_str in self._written:
            return
        if self.filename == "-":
            print(item_str)
        else:
            with open(self.filename, "a+", encoding="utf-8") as fp:
                fp.write(item_str)
                fp.write("\n")
            log.info(f"Ingested: {self.filename}")
        self._written.add(item_str)
