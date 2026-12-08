import sqlite3
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import seed_db  # noqa: E402


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """A fresh copy of the seeded database, so tests never touch data/."""
    path = tmp_path / "enterprise_ops.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(seed_db.SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", seed_db.CUSTOMERS)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", seed_db.PRODUCTS)
        conn.executemany("INSERT INTO inventory VALUES (?, ?, ?)", seed_db.INVENTORY)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", seed_db.ORDERS)
    return path
