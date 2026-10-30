from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import ClassVar

from pydantic import BaseModel

from app.schemas import DataPoint


class ISampler(ABC, BaseModel):
    """Base sampler interface. Consumes a DataPoint stream; yields tagged DataPoints."""

    name: ClassVar[str]
    description: ClassVar[str] = ""

    @abstractmethod
    def sample(self, p: Iterable[DataPoint]) -> Iterator[DataPoint]:
        """Consume DataPoints, yield DataPoints with split name tagged at metadata.split."""
        pass
