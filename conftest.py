"""Use one canonical temporary path spelling for filesystem assertions on Windows."""

from pathlib import Path
import tempfile

import pytest


@pytest.fixture(scope="session", autouse=True)
def canonical_temporary_directory():
    previous = tempfile.tempdir
    tempfile.tempdir = str(Path(tempfile.gettempdir()).resolve())
    try:
        yield
    finally:
        tempfile.tempdir = previous
