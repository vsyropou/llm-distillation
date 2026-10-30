from typing import ClassVar

from pydantic import Field

from app.compose.transform.interface import ITransformer
from app.schemas import DataPoint, Feature


class MapTransformer(ITransformer):
    """Rewrite feature values through a per-field mapping."""

    name: ClassVar[str] = "map"
    description: ClassVar[str] = "Replaces features[name] via the configured map; unmapped values pass through."

    fields: dict[str, dict[Feature, Feature]] = Field(
        description="Per-field mapping: {field_name: {from_value: to_value}}",
    )

    def transform(self, p: DataPoint) -> list[DataPoint]:
        features = p.features.copy()
        for name, mapping in self.fields.items():
            if name in features:
                features[name] = mapping.get(features[name], features[name])
        return [DataPoint(features=features, metadata=p.metadata)]
