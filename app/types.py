"""
Internal types, used from other components.
"""

from enum import StrEnum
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
        Labels.HALF_TRUE: None,  # ambiguous — leave this up for experimentation
        Labels.BARELY_TRUE: False,
        Labels.FALSE: False,
        Labels.EXTREMELY_FALSE: False,
    }
)
