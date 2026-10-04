"""Generic equality filter transformer."""

from typing import ClassVar

from pydantic import Field

from app.pipeline.transformers.base import Transformer
from app.schemas import Document


class FilterTransformer(Transformer):
    """Keep documents whose metadata field equals a configured value; drop the rest."""

    name: ClassVar[str] = "filter"
    description: ClassVar[str] = "Keeps documents where metadata[field] == value; drops others"

    field: str = Field(description="The metadata field to compare.")
    value: str = Field(description="The value to match.")

    def transform(self, document: Document) -> list[Document]:
        # Resolve field: top-level Document attr wins, then metadata dict. Lets one transformer
        # look at `split`, `source`, or any metadata key without ordering tricks.
        resolved = getattr(document, self.field, document.metadata.get(self.field))
        return [document] if resolved == self.value else []
