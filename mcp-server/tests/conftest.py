"""Shared fixtures: build one fresh dataset per test session in a temp folder."""

import os
import sqlite3
from contextlib import closing
from datetime import date

import pytest

from data import generate


@pytest.fixture(scope="session", autouse=True)
def db_path(tmp_path_factory):
    """Generate the dataset and point the server at it via STORAGE_LAB_DB."""
    path = generate.build(tmp_path_factory.mktemp("db") / "storage_lab.db")
    old = os.environ.get("STORAGE_LAB_DB")
    os.environ["STORAGE_LAB_DB"] = str(path)
    yield path
    if old is None:
        os.environ.pop("STORAGE_LAB_DB", None)
    else:
        os.environ["STORAGE_LAB_DB"] = old


@pytest.fixture(scope="session")
def db(db_path):
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        yield conn


@pytest.fixture(scope="session")
def window_days():
    """Every month-end / quarter-end window day (surge + recede) in the history."""
    return {d for w in generate.period_end_windows(generate.START, generate.END) for d in w.days}


def pct_series(db, cluster):
    """[(date, percent full)] for one cluster, oldest first."""
    usable = db.execute("SELECT usable_tb FROM clusters WHERE name = ?", (cluster,)).fetchone()[0]
    return [
        (date.fromisoformat(r["day"]), r["used_tb"] / usable * 100)
        for r in db.execute(
            "SELECT day, used_tb FROM capacity_daily WHERE cluster = ? ORDER BY day", (cluster,))
    ]
