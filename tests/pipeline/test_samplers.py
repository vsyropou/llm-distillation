"""Tests for StratifiedSampler."""

import pytest

from app.pipeline.samplers import StratifiedSampler
from app.schemas import Document


def _docs(labels):
    return [Document(source=f"s{i}", metadata={"Label": label}) for i, label in enumerate(labels)]


class TestStratifiedSampler:
    def test_validates_splits_sum(self):
        ## WHEN: splits do not sum to 1
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="splits must sum"):
            StratifiedSampler(label_field="Label", splits={"train": 0.5, "test": 0.4})

    def test_validates_two_or_three_splits(self):
        ## WHEN: fewer than two splits are provided
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="2 or 3"):
            StratifiedSampler(label_field="Label", splits={"train": 1.0})

    def test_two_way_split(self):
        ## GIVEN: 100 docs balanced across two labels and a 80/20 sampler
        docs = _docs(["true"] * 50 + ["false"] * 50)
        sampler = StratifiedSampler(label_field="Label", splits={"train": 0.8, "test": 0.2}, shuffle=False)

        ## WHEN: sample is called
        out = list(sampler.sample(docs))

        ## THEN: all docs get a split; both labels appear in the test split
        assert len(out) == 100
        splits = {d.split for d in out}
        assert splits == {"train", "test"}
        # stratified: both labels should appear in the test split
        test_labels = {d.metadata["Label"] for d in out if d.split == "test"}
        assert test_labels == {"true", "false"}

    def test_three_way_split(self):
        ## GIVEN: 100 docs and a three-way 80/10/10 sampler
        docs = _docs(["true"] * 50 + ["false"] * 50)
        sampler = StratifiedSampler(label_field="Label", splits={"train": 0.8, "val": 0.1, "test": 0.1})

        ## WHEN: sample is called
        out = list(sampler.sample(docs))

        ## THEN: all three splits are populated
        assert {d.split for d in out} == {"train", "val", "test"}
        assert len(out) == 100
