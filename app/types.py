app/types.py """
Internal types, used from other components.
"""

from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any

type DataItem = Any


class Labels(StrEnum):
    TRUE = "true"
    MOSTLY_TRUE = "mostly-true"
    HALF_TRUE = "half-true"
    BARELY_TRUE = "barely-true"
    FALSE = "false"
    EXTREMELY_FALSE = "extremely-false"


QUANTIZED_LABELS = MappingProxyType(
    {
        Labels.TRUE: True,
        Labels.MOSTLY_TRUE: True,
        Labels.HALF_TRUE: None,  # ambiguous — decide: True or False?
        Labels.BARELY_TRUE: False,
        Labels.FALSE: False,
        Labels.EXTREMELY_FALSE: False,
    }
)
