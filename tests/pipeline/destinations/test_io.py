"""Tests for FileDestination."""

import json
import sys
import tempfile
from io import StringIO

import pytest

from app.pipeline.destinations.io import FileDestination
from app.schemas import Document


class TestFileDestination:
    def test_init_default(self):
        ## WHEN: a destination is created with only a filename
        dest = FileDestination(filename="x.txt")

        ## THEN: defaults are applied
        assert dest.filename == "x.txt"
        assert dest.as_json is False

    def test_write_string(self):
        ## GIVEN: an item and a tempfile destination
        item = {"k": "v"}
        with tempfile.NamedTemporaryFile() as tmp:
            ## WHEN: ingest is called without as_json
            dest = FileDestination(filename=tmp.name)
            dest.ingest(item)

            ## THEN: the repr is appended with a newline
            assert open(tmp.name, encoding="utf-8").read() == "{'k': 'v'}\n"

    def test_write_json(self):
        ## GIVEN: an item and a tempfile destination with as_json=True
        item = {"k": "v"}
        with tempfile.NamedTemporaryFile() as tmp:
            ## WHEN: ingest is called
            dest = FileDestination(filename=tmp.name, as_json=True)
            dest.ingest(item)

            ## THEN: the JSON-encoded line is appended with a newline
            assert open(tmp.name, encoding="utf-8").read() == json.dumps(item) + "\n"

    def test_stdout(self):
        ## GIVEN: stdout redirected to a buffer
        captured = StringIO()
        sys.stdout = captured
        try:
            ## WHEN: filename '-' is used
            FileDestination(filename="-").ingest({"k": "v"})

            ## THEN: the repr is written to stdout
            assert captured.getvalue().strip() == "{'k': 'v'}"
        finally:
            sys.stdout = sys.__stdout__

    @pytest.mark.parametrize(
        "item,as_json,expected",
        [
            ({"k": "v"}, False, "{'k': 'v'}"),
            ({"k": "v"}, True, '{"k": "v"}'),
            (123, False, "123"),
            (123, True, "123"),
            (
                Document(source="s", metadata={"k": "v"}),
                True,
                '{"source":"s","metadata":{"k":"v"},"messages":null,"split":null}',
            ),
        ],
    )
    def test_serialization(self, item, as_json, expected):
        ## GIVEN: an item and a destination with the given as_json flag
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            ## WHEN: ingest is called
            FileDestination(filename=tmp.name, as_json=as_json).ingest(item)

            ## THEN: the file contains the expected serialization plus newline
            assert open(tmp.name, encoding="utf-8").read() == f"{expected}\n"
