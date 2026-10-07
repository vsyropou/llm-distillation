"""Tests for FileDestination."""

from app.pipeline.destinations.io import FileDestination


class TestFileDestination:
    def test_appends_new_items(self, tmp_path):
        ## GIVEN: an empty target
        target = tmp_path / "out.txt"
        dest = FileDestination(filename=str(target), skip_existing=True)

        ## WHEN: two items are ingested
        dest.ingest("a")
        dest.ingest("b")

        ## THEN: both lines are written
        assert target.read_text().splitlines() == ["a", "b"]

    def test_skips_existing_items(self, tmp_path):
        ## GIVEN: a target already containing 'a'
        target = tmp_path / "out.txt"
        target.write_text("a\n")
        dest = FileDestination(filename=str(target), skip_existing=True)

        ## WHEN: a duplicate and a new item are ingested
        dest.ingest("a")
        dest.ingest("b")

        ## THEN: only the new item is appended
        assert target.read_text().splitlines() == ["a", "b"]

    def test_skips_duplicates_within_run(self, tmp_path):
        ## GIVEN: a fresh target
        target = tmp_path / "out.txt"
        dest = FileDestination(filename=str(target), skip_existing=True)

        ## WHEN: the same item is ingested twice
        dest.ingest("a")
        dest.ingest("a")

        ## THEN: it is written once
        assert target.read_text().splitlines() == ["a"]
