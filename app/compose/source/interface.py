from abc import ABC
from collections.abc import Iterable
from typing import Any, ClassVar

from pydantic import BaseModel


class ISource(ABC, BaseModel, Iterable[Any]):
    name: ClassVar[str]
    description: ClassVar[str] = ""

    class Config:
        extra = "forbid"
