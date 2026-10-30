from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel

from app.schemas import DataPoint


class ITransformer(ABC, BaseModel):
    name: ClassVar[str]
    description: ClassVar[str] = ""

    @abstractmethod
    def transform(self, p: DataPoint) -> list[DataPoint]:
        pass

    def __call__(self, p: DataPoint) -> list[DataPoint]:
        return self.transform(p)
