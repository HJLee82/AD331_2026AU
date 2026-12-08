import sqlite3
from pathlib import Path

import pytest

from src.server.tools.database import UnsafeQueryError, run_readonly_query, validate_readonly


def test_simple_select(db_path: Path) -> None:
    out = run_readonly_query("SELECT COUNT(*) AS n FROM orders WHERE status = 'PENDING'", db_path)
    assert out.splitlines()[0] == "n"
    assert out.splitlines()[2] == "3"


def test_join_and_cte(db_path: Path) -> None:
    sql = """
    WITH pending AS (SELECT * FROM orders WHERE status = 'PENDING')
    SELECT c.name, SUM(p.quantity * pr.unit_price) AS value
    FROM pending p JOIN customers c USING (customer_id) JOIN products pr USING (sku)
    GROUP BY c.name ORDER BY value DESC
    """
    out = run_readonly_query(sql, db_path)
    assert "Cascade Logistics" in out
    assert "(2 rows)" in out


def test_keyword_inside_string_literal_is_allowed(db_path: Path) -> None:
    assert run_readonly_query("SELECT 'please DROP me' AS msg", db_path).splitlines()[2] == "please DROP me"


def test_replace_function_is_allowed(db_path: Path) -> None:
    assert "SKU90210" in run_readonly_query("SELECT replace(sku, '-', '') FROM products", db_path)


def test_row_cap(db_path: Path) -> None:
    out = run_readonly_query("SELECT * FROM orders", db_path, max_rows=3)
    assert "truncated at 3" in out


def test_empty_result(db_path: Path) -> None:
    assert run_readonly_query("SELECT * FROM orders WHERE 1 = 0", db_path) == "Query returned 0 rows."


def test_sql_error_propagates(db_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        run_readonly_query("SELECT nope FROM orders", db_path)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "UPDATE orders SET status = 'X'",
        "INSERT INTO customers VALUES (9, 'x', 'y', 'z')",
        "ALTER TABLE orders ADD COLUMN x TEXT",
        "TRUNCATE TABLE orders",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "PRAGMA query_only = OFF",
        "REPLACE INTO customers VALUES (1, 'x', 'y', 'z')",
        "CREATE TABLE t (x INT)",
        "VACUUM",
        "SELECT 1; DROP TABLE orders",
        "WITH x AS (SELECT 1) DELETE FROM orders",
        "delete from orders",
        "",
    ],
)
def test_rejects_writes(sql: str, db_path: Path) -> None:
    with pytest.raises(UnsafeQueryError):
        run_readonly_query(sql, db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 8


def test_validate_accepts_union() -> None:
    validate_readonly("SELECT sku FROM products UNION SELECT sku FROM inventory")
