"""Required tests 6-7 + regression tests for audit fixes #1-#3."""
import sqlite3
import time

import pytest

from src.client.agent_loop import server_params
from src.server.tools.calculator import safe_eval
from src.server.tools.database import UnsafeQueryError, run_readonly_query


def table_rows(db_path):
    with sqlite3.connect(db_path) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("customers", "products", "inventory", "orders")}


# Test 6: writes and stacked queries are rejected, and the DB is unchanged
@pytest.mark.parametrize("sql", [
    "DROP TABLE inventory",
    "UPDATE orders SET status = 'CANCELLED'",
    "INSERT INTO customers VALUES (99, 'Evil', 'Nowhere', 'Gold')",
    "SELECT 1; DROP TABLE inventory",
])
def test_sql_writes_rejected(db_path, sql):
    before = table_rows(db_path)
    with pytest.raises(UnsafeQueryError):
        run_readonly_query(sql, db_path)
    assert table_rows(db_path) == before


# Test 7: code-execution payload is rejected
def test_import_payload_rejected():
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('echo HACKED')")


# ---------- Audit regressions ----------
def test_audit1_nested_power_rejected_fast():
    started = time.perf_counter()
    with pytest.raises(ValueError, match="too large"):
        safe_eval("((10**1000)**1000)**1000")
    assert time.perf_counter() - started < 1


def test_audit2_runaway_query_times_out(db_path):
    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        run_readonly_query(
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r",
            db_path,
        )
    assert time.perf_counter() - started < 5


def test_audit3_server_never_gets_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-should-not-leak")
    assert "OPENAI_API_KEY" not in server_params().env