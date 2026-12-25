"""Shared fixtures for tests that open a disposable Cephalon library."""

import shutil

import pytest


@pytest.fixture(scope="session")
def empty_library_db(tmp_path_factory):
    from cephalon_core import storage
    from cephalon_core.config import Settings

    # Pay for the full migration sequence once. Close the file before copying
    # so each test can still commit, reopen and recover its own real database.
    directory = tmp_path_factory.mktemp("empty-library")
    settings = Settings()
    settings.data_dir = str(directory)
    storage.connect_sqlite(settings).close()
    return directory / "meta.db"


@pytest.fixture
def library_dirs(tmp_path, monkeypatch, empty_library_db):
    for name in ("data", "model", "metrics"):
        monkeypatch.setenv(f"CEPHALON_{name.upper()}_DIR", str(tmp_path / name))
    data = tmp_path / "data"
    data.mkdir()
    shutil.copyfile(empty_library_db, data / "meta.db")
