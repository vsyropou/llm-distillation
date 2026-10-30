from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel

from app.schemas import DataPoint


class ISink(ABC, BaseModel):
    name: ClassVar[str]
    description: ClassVar[str] = ""

    @abstractmethod
    def ingest(self, p: list[DataPoint]) -> None:
        pass
