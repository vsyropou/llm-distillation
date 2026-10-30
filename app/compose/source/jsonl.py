import json
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field, FilePath

from app.compose.source.interface import ISource


class JSONLSource(ISource):
    name: ClassVar[str] = "jsonl"
    description: ClassVar[str] = "Source for reading data from a JSON Lines file"

    file_path: FilePath = Field(description="Path to the JSONL file to read")

    def __iter__(self) -> Any:
        """Reads a JSONL file line by line."""
        file_path = Path(self.file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.file_path}")

        cursor = 0

        with open(file_path, "r", encoding="utf-8") as file:  # noqa: UP015
            for line in file:
                cursor += 1

                # skip whitespaces
                if line.isspace() or not line:
                    continue

                try:
                    # Deserialize the JSON line
                    data = json.loads(line)

                    yield data
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at line {cursor}: {line}") from e
