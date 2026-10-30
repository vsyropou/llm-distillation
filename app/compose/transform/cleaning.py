"""
Text cleaning transformers for the pipeline.
"""

from typing import ClassVar, cast

from pydantic import Field

from app.compose.transform.interface import ITransformer
from app.schemas import DataPoint, Feature


class OrderFeatureTransformer(ITransformer):
    """
    Transformer that splits and orders a string field by a delimiter into an ordered list.
    """

    name: ClassVar[str] = "split_order"
    description: ClassVar[str] = "Splits a string field by a delimiter into an ordered list"

    field: str = Field(description="The metadata field to split.")
    delimiter: str = Field(default="$", description="The delimiter to split on.")

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """
        Split the configured metadata field into an ordered list.
        """

        features = p.features.copy()
        value = cast(str, features[self.field])

        updated = sorted(s.strip() for s in value.split(self.delimiter) if s.strip())

        features[self.field] = ",".join(updated)
        return [DataPoint(features=features, metadata=p.metadata)]


class DropNullsTransformer(ITransformer):
    """
    Transformer that drops records with null/empty source or null/empty listed metadata fields.
    """

    name: ClassVar[str] = "drop_nulls"
    description: ClassVar[str] = "Drops records with empty source or missing/empty listed metadata fields"

    fields: list[str] = Field(
        default_factory=list,
        description="Metadata fields that must be present and non-empty for the record to survive.",
    )

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """
        Emit [] (drop) when source is empty or any listed field is missing/empty on the metadata.
        """
        for name in self.fields:
            value = p.features.get(name)
            if value is None:
                return []
            if isinstance(value, str) and not value.strip():
                return []
        return [p]


class DeduplicateTransformer(ITransformer):
    """Transformer that drops records whose (source, metadata[...])."""

    name: ClassVar[str] = "deduplicate"
    description: ClassVar[str] = "Drops duplicate (source, speaker) pairs to prevent split leakage."

    fields: list[str] = Field(description="Metadata field identifying the speaker.")

    def __init__(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
        """Initialize the seen records state."""
        super().__init__(**kwargs)
        self._seen: set[tuple[str, str]] = set()

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """Return [] once a (source, speaker) pair has been seen, else pass the document through."""

        key = [str(p.features.get(f)) for f in self.fields]
        if key in self._seen:
            return []
        self._seen.add(tuple(key))
        return [p]


class ImputeTransformer(ITransformer):
    """
    Transformer that filters the document's metadata.
    """

    name: ClassVar[str] = "impute"
    description: ClassVar[str] = "Filters the document's metadata"

    features: dict[str, Feature] = Field(description="Impute features by a default value")

    def transform(self, p: DataPoint) -> list[DataPoint]:
        """
        Filter the document's metadata.
        """

        features = p.features.copy()
        for name, default in self.features.items():
            value = features.get(name)
            if value is None or (isinstance(value, str) and not value.strip()):
                value = default
            features[name] = value

        return [DataPoint(features=features, metadata=p.metadata)]
