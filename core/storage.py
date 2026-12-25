"""Small SQLite store for anonymous quiz attempts."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "progress.db"


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Return the database path, allowing tests to override it."""

    if db_path is not None:
        return Path(db_path)
    override = os.getenv("GEOMETRY_REVIEW_DB")
    return Path(override) if override else DEFAULT_DB_PATH


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def _database(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a connection, commit on success and always close it."""

    connection = _connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db(db_path: str | Path | None = None) -> None:
    with _database(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                preset_id TEXT,
                actual_sides INTEGER NOT NULL,
                actual_shape TEXT NOT NULL,
                guess_sides INTEGER,
                correct INTEGER NOT NULL
            )
            """
        )


def record_attempt(
    actual_sides: int,
    guess_sides: int,
    actual_shape: str,
    preset_id: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Store one quiz answer and return the new row id."""

    init_db(db_path)
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with _database(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO attempts
                (created_at, preset_id, actual_sides, actual_shape, guess_sides, correct)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                preset_id,
                int(actual_sides),
                actual_shape,
                int(guess_sides),
                int(int(actual_sides) == int(guess_sides)),
            ),
        )
        return int(cursor.lastrowid)


def get_attempts(db_path: str | Path | None = None) -> pd.DataFrame:
    """Return attempts as a data frame (newest first)."""

    path = get_db_path(db_path)
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "id",
                "created_at",
                "preset_id",
                "actual_sides",
                "actual_shape",
                "guess_sides",
                "correct",
            ]
        )

    init_db(db_path)
    with _database(db_path) as connection:
        frame = pd.read_sql_query(
            """
            SELECT id, created_at, preset_id, actual_sides, actual_shape,
                   guess_sides, correct
            FROM attempts
            ORDER BY id DESC
            """,
            connection,
        )
    if not frame.empty:
        frame["correct"] = frame["correct"].astype(bool)
    return frame
