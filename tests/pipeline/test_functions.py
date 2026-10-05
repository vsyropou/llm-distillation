"""Tests for chunk helper."""

import pytest

from app.pipeline.functions import chunk


class TestChunk:
    def test_batches(self):
        ## WHEN: chunk is applied to a 7-element range with batch_size 3
        ## THEN: yields batches of [3, 3, 1]
        assert list(chunk(iter(range(7)), batch_size=3)) == [[0, 1, 2], [3, 4, 5], [6]]

    def test_empty(self):
        ## WHEN: chunk is applied to an empty iterator
        ## THEN: yields nothing
        assert list(chunk(iter([]), batch_size=3)) == []

    def test_non_positive_raises(self):
        ## WHEN: batch_size is zero
        ## THEN: raises ValueError
        with pytest.raises(ValueError, match="batch size must be > 0"):
            list(chunk(iter([1]), batch_size=0))
