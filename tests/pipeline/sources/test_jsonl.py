"""Tests for JSONLSource."""

import json

import pytest

from app.pipeline.sources.jsonl import JSONLSource


class TestJSONLSource:
    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            pytest.param({}, [{"a": 1}, {"b": 2}, {"c": 3}], id="defaults"),
            pytest.param({"offset": 1}, [{"b": 2}, {"c": 3}], id="offset"),
            pytest.param({"offset": 1, "limit": 1}, [{"b": 2}], id="offset+limit"),
        ],
    )
    def test_basic(self, tmp_path, kwargs, expected):
        ## GIVEN: a JSONL file with three records
        f = tmp_path / "data.jsonl"
        f.write_text('{"a": 1}\n{"b": 2}\n{"c": 3}\n')

        ## WHEN / THEN: iterating honors offset/limit kwargs
        assert list(JSONLSource(file_path=f, **kwargs)) == expected

    @pytest.mark.parametrize(
        "raise_on_error,invalid_line",
        [(True, '{"bad": json}\n'), (False, '{"bad": json}\n')],
    )
    def test_invalid_json(self, tmp_path, raise_on_error, invalid_line):
        ## GIVEN: a JSONL file ending with an invalid line
        f = tmp_path / "data.jsonl"
        f.write_text('{"ok": "v"}\n' + invalid_line)
        src = JSONLSource(file_path=f, raise_on_error=raise_on_error)

        ## WHEN: the source is iterated
        if raise_on_error:
            ## THEN: raises ValueError when raise_on_error=True
            with pytest.raises(ValueError, match="Invalid JSON"):
                list(src)
        else:
            ## THEN: skips the bad line when raise_on_error=False
            assert list(src) == [{"ok": "v"}]

    def test_skip_blank_lines(self, tmp_path):
        ## GIVEN: a JSONL file with a blank line between records
        f = tmp_path / "data.jsonl"
        f.write_text('{"a": 1}\n \n{"b": 2}\n')

        ## WHEN / THEN: blank lines are skipped
        assert list(JSONLSource(file_path=f)) == [{"a": 1}, {"b": 2}]

    def test_empty_file_raises(self, tmp_path):
        ## GIVEN: an empty JSONL file
        f = tmp_path / "empty.jsonl"
        f.touch()

        ## WHEN / THEN: iterating raises RuntimeError
        with pytest.raises(RuntimeError, match="JSONL file is empty"):
            list(JSONLSource(file_path=f))

    def test_serialized_empty_string_kept(self, tmp_path):
        ## GIVEN: a JSONL file whose second line is a serialized empty string
        f = tmp_path / "data.jsonl"
        f.write_text('{"a": 1}\n' + json.dumps(""))

        ## WHEN / THEN: the empty string is deserialized and kept
        assert list(JSONLSource(file_path=f)) == [{"a": 1}, ""]
