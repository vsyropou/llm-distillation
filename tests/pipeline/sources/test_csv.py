"""Tests for CSVSource."""

from app.pipeline.sources.csv import CSVSource


class TestCSVSource:
    def test_rows_as_dicts(self, tmp_path):
        ## GIVEN: a CSV file with header and two rows
        f = tmp_path / "data.csv"
        f.write_text("a,b\n1,2\n3,4\n")

        ## WHEN / THEN: iterating yields each row as a dict
        assert list(CSVSource(file_path=f)) == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}]
