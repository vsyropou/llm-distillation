"""Stratified sampler: allocates DataPoints across train/validation/test via polars-splitters."""

from collections.abc import Iterable, Iterator
from typing import ClassVar

import polars as pl
from polars_splitters import split_into_train_eval
from pydantic import Field

from app.compose.sampler.interface import ISampler
from app.schemas import DataPoint


class StratifiedSampler(ISampler):
    """Three-way stratified split (train/validation/test) via polars-splitters."""

    name: ClassVar[str] = "stratified"
    description: ClassVar[str] = "Three-way stratified split (train/validation/test) via polars-splitters."

    label_field: str = Field("label", description="Features key carrying the class label used for stratification.")
    stratify_fields: list[str] = Field(
        default_factory=list,
        description="Additional features keys to include in the strata key alongside the label.",
    )
    train_size: float = Field(0.8, description="Proportion assigned to train.")
    validation_size: float = Field(0.1, description="Proportion assigned to validation.")
    shuffle: bool = Field(default=True, description="Shuffle rows before splitting.")
    seed: int = Field(default=42, description="Random seed for reproducibility.")

    def model_post_init(self, __context) -> None:  # type: ignore[no-untyped-def]
        """Validate sizes sum to < 1.0 (test gets the remainder, must be > 0)."""
        if self.train_size + self.validation_size >= 1.0:
            raise ValueError(
                f"train_size + validation_size must be < 1.0, got {self.train_size + self.validation_size}"
            )

    def sample(self, p: Iterable[DataPoint]) -> Iterator[DataPoint]:
        """Split data points stratified by label (+ extra fields); tag each with its split name."""
        points = list(p)

        rows = [
            {
                "_idx": i,
                self.label_field: d.features.get(self.label_field),
                **{f: d.features.get(f) for f in self.stratify_fields},
            }
            for i, d in enumerate(points)
        ]
        df = pl.DataFrame(rows)
        stratify_by = [self.label_field, *self.stratify_fields]

        # First peel train, then split what's left into validation + test.
        df_rest, df_train = split_into_train_eval(
            df, eval_rel_size=self.train_size, stratify_by=stratify_by, shuffle=self.shuffle, seed=self.seed
        )
        validation_of_rest = self.validation_size / (1 - self.train_size)
        df_validation, df_test = split_into_train_eval(
            df_rest, eval_rel_size=validation_of_rest, stratify_by=stratify_by, shuffle=self.shuffle, seed=self.seed
        )

        dfs = {"train": df_train, "validation": df_validation, "test": df_test}
        for split, split_df in dfs.items():
            for row in split_df.iter_rows(named=True):
                d = points[row["_idx"]]
                yield d.model_copy(update={"metadata": d.metadata.model_copy(update={"split": split})})
