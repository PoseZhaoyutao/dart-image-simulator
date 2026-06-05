"""Shared fixtures: an isolated DB + store per test, and a fake project tree."""
from __future__ import annotations

import sqlite3
import pytest

from webplatform import db as db_mod


@pytest.fixture()
def conn(tmp_path):
    """A fresh, schema-initialized in-file SQLite connection."""
    path = tmp_path / "platform.db"
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    db_mod.init_db(c)
    yield c
    c.close()


@pytest.fixture()
def store_dir(tmp_path):
    d = tmp_path / "store"
    d.mkdir()
    return d
