"""Read-only SQL access to the enterprise operations SQLite database."""
import time
QUERY_TIMEOUT_S = 2.0
import logging
import re
import sqlite3
from pathlib import Path

import sqlglot
from sqlglot import exp

MAX_ROWS = 100

SCHEMA_DESCRIPTION = """\
customers(customer_id INTEGER PK, name TEXT, city TEXT, tier TEXT -- Gold/Silver/Bronze)
products(sku TEXT PK, name TEXT, category TEXT, unit_price REAL)
inventory(sku TEXT FK->products, warehouse TEXT, quantity INTEGER)
orders(order_id INTEGER PK, customer_id INTEGER FK->customers, sku TEXT FK->products,
       quantity INTEGER, status TEXT -- PENDING/SHIPPED/DELIVERED/BACKORDERED,
       destination_city TEXT, order_date TEXT -- YYYY-MM-DD)"""

# Root statement types that only read data.
ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# Any of these anywhere in the tree means the query writes or escapes the sandbox.
FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Attach,
    exp.Detach,
    exp.Pragma,
    exp.Command,
)

# Keyword backstop, applied after string literals are stripped.
FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|DETACH|PRAGMA|CREATE|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)
STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")

# sqlglot warns on stderr when it falls back to an opaque Command; we reject those anyway.
logging.getLogger("sqlglot").setLevel(logging.ERROR)


class UnsafeQueryError(ValueError):
    """Raised when a query is not a single read-only SELECT statement."""


def validate_readonly(sql: str) -> None:
    """Ensure ``sql`` is exactly one read-only SELECT-style statement.

    Raises:
        UnsafeQueryError: if the statement could modify data or the schema.
    """
    if not sql.strip():
        raise UnsafeQueryError("Query is empty")

    match = FORBIDDEN_KEYWORDS.search(STRING_LITERAL.sub("''", sql))
    if match:
        raise UnsafeQueryError(f"Forbidden keyword '{match.group(1).upper()}': only SELECT queries are allowed")

    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsafeQueryError(f"Could not parse SQL: {exc}") from None

    if len(statements) != 1:
        raise UnsafeQueryError(f"Exactly one statement is allowed, got {len(statements)}")

    root = statements[0]
    if not isinstance(root, ALLOWED_ROOTS):
        raise UnsafeQueryError(f"Only SELECT queries are allowed, got {type(root).__name__.upper()}")

    forbidden = root.find(*FORBIDDEN_NODES)
    if forbidden is not None:
        raise UnsafeQueryError(f"Query contains a forbidden {type(forbidden).__name__.upper()} clause")


def run_readonly_query(sql: str, db_path: Path, max_rows: int = MAX_ROWS) -> str:
    """Validate and execute a SELECT query, returning a pipe-delimited table.

    The connection is opened in SQLite read-only mode with ``query_only`` set,
    so writes fail even if validation were bypassed.

    Raises:
        UnsafeQueryError: if validation fails.
        FileNotFoundError: if the database file does not exist.
        sqlite3.Error: on SQL execution errors (bad column, etc.).
    """
    validate_readonly(sql)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}; run scripts/seed_db.py")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    # Audit fix #2: mode=ro blocks writes, not runaway reads. Abort after a deadline.
    deadline = time.monotonic() + QUERY_TIMEOUT_S
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc):
            raise TimeoutError(
                f"Query exceeded {QUERY_TIMEOUT_S:.0f}s limit. Add a LIMIT or simplify it."
            ) from None
        raise
    finally:
        conn.close()

    if not rows:
        return "Query returned 0 rows."

    truncated = len(rows) > max_rows
    rows = rows[:max_rows]
    lines = [" | ".join(columns), " | ".join("---" for _ in columns)]
    lines += [" | ".join("NULL" if v is None else str(v) for v in row) for row in rows]
    footer = f"({len(rows)} rows shown, truncated at {max_rows})" if truncated else f"({len(rows)} rows)"
    return "\n".join(lines + [footer])
