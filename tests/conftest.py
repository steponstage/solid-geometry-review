from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def db_path() -> Path:
    """A unique database path inside the project (ignored by Git).

    Using a project-local path keeps tests portable and avoids touching the
    user's real progress database.
    """

    directory = PROJECT_ROOT / ".tmp"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"test-{uuid4().hex}.db"
    yield path
    path.unlink(missing_ok=True)
