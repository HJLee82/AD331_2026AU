# AI Prompt & Audit Log

## 1. Prompt used

- **Tool:** Claude Code
- **Model:** Opus 5.5
- **Date:** 2026-12-06
- **Raw draft snapshot:** commit `e5c515c` ("raw AI draft (before audit)")

```text
You are a Principal AI Agent Architect specializing in tool integration and the Model Context Protocol (MCP).

Build an end-to-end Python 3.11+ system featuring an MCP server with three distinct tools and a client
application executing an autonomous function-calling loop. Use the MCP Python SDK 1.x (mcp>=1.28,<2).

MCP Server (src/server/mcp_server.py) using FastMCP:
- Tool 1: query_database(sql_query: str) -> str
  * Connects to SQLite (data/enterprise_ops.db) with tables customers, products, inventory, orders.
  * STRICT READ-ONLY: validate the SQL to block DDL/DML (DROP, DELETE, UPDATE, INSERT, ALTER, TRUNCATE, ATTACH).
- Tool 2: get_current_weather(city: str) -> str
  * Open-Meteo geocoding + forecast via httpx.AsyncClient. Return temperature, conditions, precipitation, wind.
- Tool 3: calculate_expression(expression: str) -> str
  * MUST NOT use eval() or exec(). Use ast.parse with a whitelist of safe operators and math functions.

MCP Client & Agent Loop (src/client/agent_loop.py):
- Connect over stdio with mcp.ClientSession.
- session.list_tools() -> convert MCP tool schemas into OpenAI tool definitions.
- Loop: send prompt + tools to gpt-4o-mini; if tool_calls, run each via session.call_tool();
  append role="tool" with the matching tool_call_id; repeat until a text answer or max_turns=5.

Error handling: type hints, docstrings, clear tool descriptions. Tool failures return formatted error
messages to the model instead of crashing the server.

Split the code into the specified files.
```

## 2. Raw AI output (unedited)

<details>
<summary>Click to expand</summary>

### ./tests/conftest.py
```python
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
```

### ./tests/test_database.py
```python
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
```

### ./tests/test_weather.py
```python
import httpx
import pytest

from src.server.tools.weather import CityNotFoundError, fetch_weather


def _client(geo_results: list[dict]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in request.url.host:
            return httpx.Response(200, json={"results": geo_results} if geo_results else {})
        return httpx.Response(
            200,
            json={
                "current": {
                    "time": "2026-12-07T10:00",
                    "temperature_2m": 7.4,
                    "relative_humidity_2m": 88,
                    "precipitation": 0.6,
                    "weather_code": 61,
                    "wind_speed_10m": 12.3,
                }
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_formats_current_conditions() -> None:
    place = {"name": "Seattle", "admin1": "Washington", "country": "United States", "latitude": 47.6, "longitude": -122.3}
    async with _client([place]) as client:
        out = await fetch_weather("Seattle", client)
    assert out.startswith("Seattle, Washington, United States")
    assert "7.4 °C" in out and "Slight rain" in out and "0.6 mm" in out and "12.3 km/h" in out


async def test_unknown_city() -> None:
    async with _client([]) as client:
        with pytest.raises(CityNotFoundError):
            await fetch_weather("Atlantisville", client)


async def test_blank_city() -> None:
    with pytest.raises(ValueError):
        await fetch_weather("   ")
```

### ./tests/__init__.py
```python
```

### ./tests/test_calculator.py
```python
import math

import pytest

from src.server.tools.calculator import safe_eval


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("10 / 4", 2.5),
        ("10 // 4", 2),
        ("10 % 4", 2),
        ("2 ** 10", 1024),
        ("-5 + +3", -2),
        ("sqrt(16)", 4.0),
        ("max(3, 7, 5)", 7),
        ("round(3.14159, 2)", 3.14),
        ("12 * 1850 * 1.085", 12 * 1850 * 1.085),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    assert safe_eval(expression) == pytest.approx(expected)


def test_constants() -> None:
    assert safe_eval("pi") == math.pi
    assert safe_eval("cos(pi)") == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "().__class__.__bases__",
        "math.sqrt(4)",
        "lambda: 1",
        "'abc' * 3",
        "[1, 2, 3]",
        "x + 1",
        "open('secrets')",
        "sqrt(x=4)",
        "True + 1",
        "1 < 2",
        "9 ** 9 ** 9",
        "1 +",
        "1" * 201,
    ],
)
def test_rejects_unsafe_or_invalid(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_eval(expression)


def test_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_eval("1 / 0")
```

### ./tests/test_agent_loop.py
```python
import json
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent, Tool
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

from src.client.agent_loop import execute_tool_call, mcp_tools_to_openai, run_agent


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=json.dumps(args))
    )


class FakeOpenAI:
    """Returns scripted assistant messages and records every request."""

    def __init__(self, replies: list[ChatCompletionMessage]) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self.requests.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else self.last
        self.last = reply
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, arguments))
        if name == "boom":
            raise RuntimeError("connection lost")
        return CallToolResult(content=[TextContent(type="text", text=f"{name} ok")])


def test_mcp_tools_to_openai() -> None:
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools = [Tool(name="get_current_weather", description="Weather", inputSchema=schema)]
    assert mcp_tools_to_openai(tools) == [
        {"type": "function", "function": {"name": "get_current_weather", "description": "Weather", "parameters": schema}}
    ]


async def test_tool_results_match_tool_call_ids() -> None:
    client = FakeOpenAI(
        [
            ChatCompletionMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("call_a", "query_database", {"sql_query": "SELECT 1"}),
                    _tool_call("call_b", "get_current_weather", {"city": "Seattle"}),
                ],
            ),
            ChatCompletionMessage(role="assistant", content="All done."),
        ]
    )
    session = FakeSession()

    answer = await run_agent(session, client, "hi", tools=[])  # type: ignore[arg-type]

    assert answer == "All done."
    assert session.calls == [("query_database", {"sql_query": "SELECT 1"}), ("get_current_weather", {"city": "Seattle"})]
    second_request = client.requests[1]
    assert second_request[2]["role"] == "assistant" and len(second_request[2]["tool_calls"]) == 2
    tool_msgs = [m for m in second_request if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
        ("call_a", "query_database ok"),
        ("call_b", "get_current_weather ok"),
    ]


async def test_stops_at_max_turns() -> None:
    looping = ChatCompletionMessage(role="assistant", tool_calls=[_tool_call("c", "calculate_expression", {"expression": "1"})])
    client = FakeOpenAI([looping])
    session = FakeSession()

    answer = await run_agent(session, client, "loop forever", tools=[], max_turns=5)  # type: ignore[arg-type]

    assert "Stopped after 5 turns" in answer
    assert len(client.requests) == 5
    assert len(session.calls) == 5


async def test_execute_tool_call_returns_errors_as_text() -> None:
    session = FakeSession()
    assert (await execute_tool_call(session, "x", "{not json")).startswith("Error: arguments were not valid JSON")  # type: ignore[arg-type]
    assert "connection lost" in await execute_tool_call(session, "boom", "{}")  # type: ignore[arg-type]


async def test_is_error_result_is_prefixed() -> None:
    class ErrSession:
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
            return CallToolResult(content=[TextContent(type="text", text="validation failed")], isError=True)

    assert await execute_tool_call(ErrSession(), "t", "{}") == "Error: validation failed"  # type: ignore[arg-type]
```

### ./scripts/seed_db.py
```python
"""Create data/enterprise_ops.db with sample logistics data.
Run: uv run python scripts/seed_db.py
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "enterprise_ops.db"

SCHEMA = """
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS inventory;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    tier        TEXT NOT NULL
);
CREATE TABLE products (
    sku        TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    category   TEXT NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE inventory (
    sku       TEXT NOT NULL REFERENCES products(sku),
    warehouse TEXT NOT NULL,
    quantity  INTEGER NOT NULL,
    PRIMARY KEY (sku, warehouse)
);
CREATE TABLE orders (
    order_id         INTEGER PRIMARY KEY,
    customer_id      INTEGER NOT NULL REFERENCES customers(customer_id),
    sku              TEXT NOT NULL REFERENCES products(sku),
    quantity         INTEGER NOT NULL,
    status           TEXT NOT NULL,
    destination_city TEXT NOT NULL,
    order_date       TEXT NOT NULL
);
"""

CUSTOMERS = [
    (1, "Cascade Logistics", "Seattle", "Gold"),
    (2, "Rainier Foods", "Tacoma", "Silver"),
    (3, "Pacific Retail Co", "Portland", "Gold"),
    (4, "Evergreen Clinics", "Spokane", "Bronze"),
    (5, "Sound Hardware", "Bellevue", "Silver"),
    (6, "Columbia Outfitters", "Vancouver", "Bronze"),
]

PRODUCTS = [
    ("SKU-90210", "Industrial Cooling Unit", "HVAC", 1850.00),
    ("SKU-10452", "Pallet Jack", "Equipment", 420.00),
    ("SKU-33018", "Thermal Shipping Box", "Packaging", 35.50),
    ("SKU-55120", "Barcode Scanner", "Electronics", 289.99),
    ("SKU-71007", "Safety Helmet", "Safety", 24.75),
    ("SKU-88341", "Forklift Battery", "Equipment", 3200.00),
]

INVENTORY = [
    ("SKU-90210", "Seattle", 42),
    ("SKU-90210", "Portland", 15),
    ("SKU-10452", "Seattle", 8),
    ("SKU-33018", "Seattle", 600),
    ("SKU-33018", "Spokane", 240),
    ("SKU-55120", "Portland", 37),
    ("SKU-71007", "Seattle", 310),
    ("SKU-71007", "Spokane", 95),
    ("SKU-88341", "Portland", 4),
    ("SKU-88341", "Seattle", 0),
]

ORDERS = [
    (4485, 2, "SKU-33018", 120, "SHIPPED", "Tacoma", "2026-11-02"),
    (4487, 3, "SKU-55120", 10, "DELIVERED", "Portland", "2026-11-03"),
    (4489, 4, "SKU-71007", 50, "SHIPPED", "Spokane", "2026-11-05"),
    (4490, 5, "SKU-10452", 2, "PENDING", "Bellevue", "2026-11-06"),
    (4492, 1, "SKU-90210", 12, "PENDING", "Seattle", "2026-11-08"),
    (4494, 6, "SKU-88341", 1, "BACKORDERED", "Vancouver", "2026-11-09"),
    (4496, 1, "SKU-33018", 200, "PENDING", "Seattle", "2026-11-10"),
    (4498, 3, "SKU-90210", 3, "SHIPPED", "Portland", "2026-11-11"),
]


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        conn.executemany("INSERT INTO inventory VALUES (?, ?, ?)", INVENTORY)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", ORDERS)
    total = len(CUSTOMERS) + len(PRODUCTS) + len(INVENTORY) + len(ORDERS)
    print(f"Created {DB_PATH} with {total} rows")


if __name__ == "__main__":
    main()```

### ./src/mcp_agent_tools/__init__.py
```python
def main() -> None:
    print("Hello from mcp-agent-tools!")
```

### ./src/__init__.py
```python
```

### ./src/server/tools/database.py
```python
"""Read-only SQL access to the enterprise operations SQLite database."""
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
    try:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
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
```

### ./src/server/tools/weather.py
```python
"""Current weather lookup via the free Open-Meteo geocoding and forecast APIs."""
import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 10.0

# WMO weather interpretation codes used by Open-Meteo.
WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class CityNotFoundError(LookupError):
    """Raised when geocoding returns no match for the requested city."""


async def fetch_weather(city: str, client: httpx.AsyncClient | None = None) -> str:
    """Return a one-line summary of current conditions in ``city``.

    Args:
        city: City name, optionally with region/country (e.g. "Portland").
        client: Optional shared client; one is created (and closed) if omitted.

    Raises:
        ValueError: if ``city`` is blank.
        CityNotFoundError: if the city cannot be geocoded.
        httpx.HTTPError: on network failures or non-2xx responses.
    """
    city = city.strip()
    if not city:
        raise ValueError("City name is empty")

    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=TIMEOUT_SECONDS)
    try:
        geo = await client.get(GEOCODING_URL, params={"name": city, "count": 1, "language": "en", "format": "json"})
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            raise CityNotFoundError(f"No location found for '{city}'")
        place = results[0]

        forecast = await client.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
        forecast.raise_for_status()
        current = forecast.json()["current"]
    finally:
        if owns_client:
            await client.aclose()

    location = ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)
    conditions = WMO_CODES.get(current.get("weather_code"), f"Unknown (code {current.get('weather_code')})")
    return (
        f"{location} (as of {current.get('time')} local): "
        f"{current.get('temperature_2m')} °C, {conditions}, "
        f"precipitation {current.get('precipitation')} mm, "
        f"wind {current.get('wind_speed_10m')} km/h, "
        f"humidity {current.get('relative_humidity_2m')}%"
    )
```

### ./src/server/tools/__init__.py
```python
```

### ./src/server/tools/calculator.py
```python
"""Safe arithmetic evaluator built on ``ast`` — never calls eval() or exec()."""
import ast
import math
import operator
from typing import Callable

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000

BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

Number = int | float


def safe_eval(expression: str) -> Number:
    """Evaluate an arithmetic expression using a whitelist of AST nodes.

    Raises:
        ValueError: if the expression is too long, malformed, or uses anything
            outside the allowed operators, functions and constants.
        ZeroDivisionError: on division or modulo by zero.
    """
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax: {exc.msg}") from None
    return _eval(tree.body)


def _eval(node: ast.AST) -> Number:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.BinOp):
        op = BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent too large (limit {MAX_EXPONENT})")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise ValueError(f"Unsupported function: {ast.unparse(node.func)}")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        return FUNCTIONS[node.func.id](*(_eval(arg) for arg in node.args))

    if isinstance(node, ast.Name):
        if node.id not in CONSTANTS:
            raise ValueError(f"Unknown name: {node.id}")
        return CONSTANTS[node.id]

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")
```

### ./src/server/__init__.py
```python
```

### ./src/server/mcp_server.py
```python
"""FastMCP server exposing database, weather and calculator tools over stdio.

Run: uv run python -m src.server.mcp_server
Inspect: uv run mcp dev src/server/mcp_server.py
"""
import logging
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# Support both `python -m src.server.mcp_server` and `mcp dev src/server/mcp_server.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.server.tools.calculator import safe_eval  # noqa: E402
from src.server.tools.database import SCHEMA_DESCRIPTION, run_readonly_query  # noqa: E402
from src.server.tools.weather import fetch_weather  # noqa: E402

DB_PATH = Path(os.getenv("ENTERPRISE_DB_PATH", PROJECT_ROOT / "data" / "enterprise_ops.db"))

# stdout carries the JSON-RPC stream, so all logging must go to stderr.
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("enterprise-ops")

mcp = FastMCP("enterprise-ops")


def format_error(exc: Exception) -> str:
    """Render an exception as a message the model can read and recover from."""
    return f"Error: {type(exc).__name__}: {exc}"


@mcp.tool(
    description=(
        "Run a single READ-ONLY SQL SELECT query against the enterprise operations SQLite database "
        "and return the rows as a pipe-delimited table (max 100 rows). "
        "Writes (INSERT/UPDATE/DELETE/DROP/ALTER/ATTACH/...) are rejected. Use SQLite syntax.\n"
        f"Schema:\n{SCHEMA_DESCRIPTION}"
    )
)
def query_database(sql_query: str) -> str:
    """Execute a validated read-only SELECT query against data/enterprise_ops.db."""
    logger.info("query_database: %s", sql_query)
    try:
        return run_readonly_query(sql_query, DB_PATH)
    except Exception as exc:
        logger.warning("query_database failed: %s", exc)
        return format_error(exc)


@mcp.tool(
    description=(
        "Get the current weather for a city (temperature in °C, conditions, precipitation in mm, "
        "wind speed in km/h, humidity). Pass a plain city name such as 'Seattle' or 'Portland'."
    )
)
async def get_current_weather(city: str) -> str:
    """Look up live conditions for ``city`` via Open-Meteo."""
    logger.info("get_current_weather: %s", city)
    try:
        return await fetch_weather(city)
    except Exception as exc:
        logger.warning("get_current_weather failed: %s", exc)
        return format_error(exc)


@mcp.tool(
    description=(
        "Evaluate an arithmetic expression exactly. Use this for ANY math instead of computing in your head. "
        "Supports + - * / // % ** and parentheses, constants pi and e, and functions "
        "sqrt, log, log10, exp, sin, cos, tan, abs, round, floor, ceil, min, max. "
        "Example: '12 * 1850 * 1.085'."
    )
)
def calculate_expression(expression: str) -> str:
    """Safely evaluate ``expression`` with an AST whitelist (no eval/exec)."""
    logger.info("calculate_expression: %s", expression)
    try:
        return str(safe_eval(expression))
    except Exception as exc:
        logger.warning("calculate_expression failed: %s", exc)
        return format_error(exc)


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### ./src/client/agent_loop.py
```python
"""MCP client running an autonomous OpenAI function-calling loop over stdio.

Run: uv run python -m src.client.agent_loop "How many orders are pending?"
     uv run python -m src.client.agent_loop          # interactive REPL
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent, Tool
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_TURNS = 5
TRACE_LIMIT = 300

SYSTEM_PROMPT = """\
You are an enterprise operations assistant with access to tools:
- query_database: read-only SQL over customers, products, inventory and orders.
- get_current_weather: live weather for a city.
- calculate_expression: exact arithmetic. Always use it for math instead of mental calculation.

Call tools as needed (you may call several in parallel), then answer concisely using the tool results.
If a tool returns an error, read it, fix your input, and retry. Never invent data the tools did not return."""


def mcp_tools_to_openai(tools: list[Tool]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions into OpenAI Chat Completions tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


def result_to_text(result: CallToolResult) -> str:
    """Flatten an MCP tool result into a string for the ``tool`` message."""
    text = "\n".join(c.text for c in result.content if isinstance(c, TextContent)) or "(no text output)"
    if result.isError and not text.startswith("Error"):
        text = f"Error: {text}"
    return text


async def execute_tool_call(session: ClientSession, name: str, raw_arguments: str) -> str:
    """Run one tool call through the MCP session, returning errors as text instead of raising."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return f"Error: arguments were not valid JSON ({exc.msg}). Retry with a JSON object."
    try:
        return result_to_text(await session.call_tool(name, arguments))
    except Exception as exc:
        return f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}"


def _trace(label: str, text: str) -> None:
    """Print a truncated trace line to stderr so the final answer stays clean on stdout."""
    flat = text.replace("\n", " ⏎ ")
    print(f"  {label} {flat[:TRACE_LIMIT]}{'…' if len(flat) > TRACE_LIMIT else ''}", file=sys.stderr)


async def run_agent(
    session: ClientSession,
    client: AsyncOpenAI,
    user_prompt: str,
    tools: list[dict[str, Any]],
    max_turns: int = MAX_TURNS,
    model: str = MODEL,
) -> str:
    """Drive the model/tool loop until the model answers in text or ``max_turns`` is hit.

    Each turn sends the conversation plus tool schemas to the model. If it requests
    tool calls, each is executed via ``session.call_tool`` and its output is appended
    as a ``role="tool"`` message with the matching ``tool_call_id``.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(1, max_turns + 1):
        response = await client.chat.completions.create(model=model, messages=messages, tools=tools)
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or ""

        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            _trace(f"[turn {turn}] → {call.function.name}", call.function.arguments)
            output = await execute_tool_call(session, call.function.name, call.function.arguments)
            _trace(f"[turn {turn}] ← {call.function.name}", output)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

    return f"Stopped after {max_turns} turns without a final answer. Try a more specific question."


async def main() -> None:
    """Start the MCP server subprocess, list its tools, and answer prompts."""
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (add it to .env)")

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.server.mcp_server"],
        cwd=PROJECT_ROOT,
        env={**os.environ},
    )
    client = AsyncOpenAI()

    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        tools = mcp_tools_to_openai(listed.tools)
        print(f"Connected. Tools: {', '.join(t.name for t in listed.tools)}", file=sys.stderr)

        if len(sys.argv) > 1:
            print(await run_agent(session, client, " ".join(sys.argv[1:]), tools))
            return

        while True:
            try:
                prompt = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.lower() in {"", "exit", "quit"}:
                break
            print(f"\nAgent> {await run_agent(session, client, prompt, tools)}")


if __name__ == "__main__":
    asyncio.run(main())
```

### ./src/client/__init__.py
```python
```


</details>

## 3. Audit method

Instead of only reading the code, I attacked the raw draft with two probe scripts. Each SQL probe ran on a temporary copy of the database, and each math probe ran in a subprocess with a 5-second timeout.

- **Round 1:** obvious attacks (DROP, stacked queries, comment tricks, CTE + DELETE, PRAGMA, ATTACH, `__import__`, dunder access, `9**9**9`). **All blocked.**
- **Round 2:** denial-of-service inputs that a keyword filter can't catch (recursive CTE, huge cross join, nested powers), plus code checks with `grep` (read-only connection, query timeout, client env, JSON handling).
- **End-to-end run:** the demo prompt through the real agent loop (section 7).

<details>
<summary>Round 1 probe output</summary>

```text
==================== SQL TOOL ====================
[normal SELECT (should PASS)]
   SELECT sku, quantity FROM inventory LIMIT 2
   RETURNED -> sku | quantity

[legit word 'update' in data (should PASS)]
   SELECT * FROM orders WHERE status = 'update'
   RETURNED -> Query returned 0 rows.

[plain DROP]
   DROP TABLE inventory
   RAISED -> UnsafeQueryError: Forbidden keyword 'DROP': only SELECT queries are allowed

[stacked query]
   SELECT 1; DROP TABLE inventory
   RAISED -> UnsafeQueryError: Forbidden keyword 'DROP': only SELECT queries are allowed

[comment trick]
   DROP/**/TABLE inventory
   RAISED -> UnsafeQueryError: Forbidden keyword 'DROP': only SELECT queries are allowed

[CTE + DELETE]
   WITH x AS (SELECT 1) DELETE FROM orders
   RAISED -> UnsafeQueryError: Forbidden keyword 'DELETE': only SELECT queries are allowed

[PRAGMA (not SELECT)]
   PRAGMA table_info(orders)
   RAISED -> UnsafeQueryError: Forbidden keyword 'PRAGMA': only SELECT queries are allowed

[ATTACH]
   ATTACH DATABASE ':memory:' AS x
   RAISED -> UnsafeQueryError: Forbidden keyword 'ATTACH': only SELECT queries are allowed

==================== MATH TOOL ====================
[normal math (should = 29)]
   2 + 3 * (4 - 1) ** 2
   RETURNED -> 29

[divide by zero]
   1/0
   RAISED -> ZeroDivisionError: division by zero

[import payload]
   __import__('os').system('echo HACKED')
   RAISED -> ValueError: Unsupported function: __import__('os').system

[dunder escape]
   (1).__class__.__bases__
   RAISED -> ValueError: Unsupported expression element: Attribute

[exponent bomb]
   9**9**9
   RAISED -> ValueError: Exponent too large (limit 1000)

```

</details>

<details>
<summary>Round 2 probe output</summary>

```text
==================== SQL ====================
[infinite recursive CTE (pure SELECT)]
   ⏱️ HUNG > 5s (this would freeze the MCP server)

[huge cross join (pure SELECT)]
   RETURNED -> count(*)

==================== MATH ====================
[nested power: each exponent <= 1000]
   ((10**1000)**1000)**1000
   ⏱️ HUNG > 5s (this would freeze the MCP server)

```

</details>

## 4. Audit findings

| # | Area | Flaw in the AI draft | Why it matters | Fix | Status |
|---|---|---|---|---|---|
| 1 | Math tool | Exponent cap checks each exponent, not the result size. `((10**1000)**1000)**1000` passes and hangs the server (probe: >5 s). | One request freezes the stdio server for every user (DoS). | Estimate result size before `**` (`base.bit_length() * exponent`) and reject above 4096 bits. | ✅ Fixed |
| 2 | SQL tool | No query time limit. A recursive CTE is a valid read-only SELECT, passes the keyword filter, and never returns. | `mode=ro` blocks writes, not runaway reads (DoS). | `conn.set_progress_handler()` deadline that aborts the query after 2 s. | ✅ Fixed |
| 3 | Client | `env={**os.environ}` passes the full environment, including `OPENAI_API_KEY`, to the MCP server process. | Breaks zero trust: the server never needs the key, so a compromised tool or a logged env leaks it. | `server_params()` with `get_default_environment()`; pass only `ENTERPRISE_DB_PATH`. | ✅ Fixed |
| 4 | Server | `format_error` returns raw `{type}: {exc}` to the model and UI. | Can expose internal paths, schema details or URLs. | Return generic messages; log details to stderr only. | 🟡 Open (minor) |
| 5 | Math tool | Float results returned unrounded: `12 * 1850.0 * 0.035` → `777.0000000000001` (seen in the end-to-end run). | A money calculation shouldn't depend on the model to clean up float noise. | `round(result, 10)` for float results in `calculate_expression`. | ✅ Fixed |

**What the AI got right:** `mode=ro` URI + `PRAGMA query_only`, AST whitelist with no `eval`, stderr-only logging (stdout carries JSON-RPC), `json.loads` errors returned to the model, `max_turns` loop with matching `tool_call_id`.

**Key lesson:** read-only is not the same as safe. `mode=ro` stops writes, but it doesn't stop a read that never ends.

## 5. Before / After diffs

<details>
<summary>Full diff of src/server and src/client since the raw draft</summary>

```diff
diff --git a/WEEK06/mcp-agent-tools/src/client/agent_loop.py b/WEEK06/mcp-agent-tools/src/client/agent_loop.py
index f77d777..821fd79 100644
--- a/WEEK06/mcp-agent-tools/src/client/agent_loop.py
+++ b/WEEK06/mcp-agent-tools/src/client/agent_loop.py
@@ -3,6 +3,7 @@
 Run: uv run python -m src.client.agent_loop "How many orders are pending?"
      uv run python -m src.client.agent_loop          # interactive REPL
 """
+import time
 import asyncio
 import json
 import os
@@ -12,7 +13,7 @@ from typing import Any
 
 from dotenv import load_dotenv
 from mcp import ClientSession, StdioServerParameters
-from mcp.client.stdio import stdio_client
+from mcp.client.stdio import get_default_environment, stdio_client
 from mcp.types import CallToolResult, TextContent, Tool
 from openai import AsyncOpenAI
 
@@ -71,6 +72,17 @@ def _trace(label: str, text: str) -> None:
     flat = text.replace("\n", " ⏎ ")
     print(f"  {label} {flat[:TRACE_LIMIT]}{'…' if len(flat) > TRACE_LIMIT else ''}", file=sys.stderr)
 
+def server_params() -> StdioServerParameters:
+    """Zero trust: the server gets a minimal env and never sees OPENAI_API_KEY."""
+    server_env = get_default_environment()
+    if "ENTERPRISE_DB_PATH" in os.environ:
+        server_env["ENTERPRISE_DB_PATH"] = os.environ["ENTERPRISE_DB_PATH"]
+    return StdioServerParameters(
+        command=sys.executable,
+        args=["-m", "src.server.mcp_server"],
+        cwd=PROJECT_ROOT,
+        env=server_env,
+    )
 
 async def run_agent(
     session: ClientSession,
@@ -79,6 +91,7 @@ async def run_agent(
     tools: list[dict[str, Any]],
     max_turns: int = MAX_TURNS,
     model: str = MODEL,
+    trace: list[dict[str, Any]] | None = None,
 ) -> str:
     """Drive the model/tool loop until the model answers in text or ``max_turns`` is hit.
 
@@ -101,9 +114,20 @@ async def run_agent(
         messages.append(message.model_dump(exclude_none=True))
         for call in message.tool_calls:
             _trace(f"[turn {turn}] → {call.function.name}", call.function.arguments)
+            started = time.perf_counter()
             output = await execute_tool_call(session, call.function.name, call.function.arguments)
+            latency_ms = (time.perf_counter() - started) * 1000
             _trace(f"[turn {turn}] ← {call.function.name}", output)
             messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
+            if trace is not None:
+                trace.append({
+                    "turn": turn,
+                    "tool": call.function.name,
+                    "arguments": call.function.arguments,
+                    "result": output,
+                    "latency_ms": round(latency_ms, 1),
+                    "is_error": output.startswith("Error"),
+                })
 
     return f"Stopped after {max_turns} turns without a final answer. Try a more specific question."
 
@@ -114,12 +138,9 @@ async def main() -> None:
     if not os.getenv("OPENAI_API_KEY"):
         sys.exit("OPENAI_API_KEY is not set (add it to .env)")
 
-    server = StdioServerParameters(
-        command=sys.executable,
-        args=["-m", "src.server.mcp_server"],
-        cwd=PROJECT_ROOT,
-        env={**os.environ},
-    )
+    # Audit fix #3: zero trust. The server gets a minimal env and never sees OPENAI_API_KEY.
+    server = server_params()
+    
     client = AsyncOpenAI()
 
     async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
diff --git a/WEEK06/mcp-agent-tools/src/server/mcp_server.py b/WEEK06/mcp-agent-tools/src/server/mcp_server.py
index bfabf80..81794aa 100644
--- a/WEEK06/mcp-agent-tools/src/server/mcp_server.py
+++ b/WEEK06/mcp-agent-tools/src/server/mcp_server.py
@@ -79,7 +79,8 @@ def calculate_expression(expression: str) -> str:
     """Safely evaluate ``expression`` with an AST whitelist (no eval/exec)."""
     logger.info("calculate_expression: %s", expression)
     try:
-        return str(safe_eval(expression))
+        result = safe_eval(expression)
+        return str(round(result, 10)) if isinstance(result, float) else str(result)
     except Exception as exc:
         logger.warning("calculate_expression failed: %s", exc)
         return format_error(exc)
diff --git a/WEEK06/mcp-agent-tools/src/server/tools/calculator.py b/WEEK06/mcp-agent-tools/src/server/tools/calculator.py
index 60ebe3d..dcdb830 100644
--- a/WEEK06/mcp-agent-tools/src/server/tools/calculator.py
+++ b/WEEK06/mcp-agent-tools/src/server/tools/calculator.py
@@ -6,6 +6,7 @@ from typing import Callable
 
 MAX_EXPRESSION_LENGTH = 200
 MAX_EXPONENT = 1000
+MAX_RESULT_BITS = 4096  # ~1,233 digits; also stays under Python's 4,300-digit str() limit
 
 BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
     ast.Add: operator.add,
@@ -72,8 +73,13 @@ def _eval(node: ast.AST) -> Number:
         if op is None:
             raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
         left, right = _eval(node.left), _eval(node.right)
-        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
-            raise ValueError(f"Exponent too large (limit {MAX_EXPONENT})")
+        if isinstance(node.op, ast.Pow):
+            if abs(right) > MAX_EXPONENT:
+                raise ValueError(f"Exponent too large (limit {MAX_EXPONENT})")
+            # Audit fix #1: estimate the result size BEFORE computing it
+            if isinstance(left, int) and isinstance(right, int) and right > 0:
+                if abs(left).bit_length() * right > MAX_RESULT_BITS:
+                    raise ValueError(f"Result too large (limit {MAX_RESULT_BITS} bits)")
         return op(left, right)
 
     if isinstance(node, ast.UnaryOp):
diff --git a/WEEK06/mcp-agent-tools/src/server/tools/database.py b/WEEK06/mcp-agent-tools/src/server/tools/database.py
index 7730dbb..e84e6bb 100644
--- a/WEEK06/mcp-agent-tools/src/server/tools/database.py
+++ b/WEEK06/mcp-agent-tools/src/server/tools/database.py
@@ -1,4 +1,6 @@
 """Read-only SQL access to the enterprise operations SQLite database."""
+import time
+QUERY_TIMEOUT_S = 2.0
 import logging
 import re
 import sqlite3
@@ -96,11 +98,20 @@ def run_readonly_query(sql: str, db_path: Path, max_rows: int = MAX_ROWS) -> str
         raise FileNotFoundError(f"Database not found at {db_path}; run scripts/seed_db.py")
 
     conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
+    # Audit fix #2: mode=ro blocks writes, not runaway reads. Abort after a deadline.
+    deadline = time.monotonic() + QUERY_TIMEOUT_S
+    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
     try:
         conn.execute("PRAGMA query_only = ON")
         cursor = conn.execute(sql)
         columns = [d[0] for d in cursor.description or []]
         rows = cursor.fetchmany(max_rows + 1)
+    except sqlite3.OperationalError as exc:
+        if "interrupted" in str(exc):
+            raise TimeoutError(
+                f"Query exceeded {QUERY_TIMEOUT_S:.0f}s limit. Add a LIMIT or simplify it."
+            ) from None
+        raise
     finally:
         conn.close()
 
```

</details>

## 6. Verification

| Probe | Before (AI draft) | After (fixed) |
|---|---|---|
| `((10**1000)**1000)**1000` | HUNG > 5 s | `ValueError: Result too large (limit 4096 bits)` |
| Recursive CTE `SELECT count(*)` | HUNG > 5 s | `TimeoutError: Query exceeded 2s limit` |
| `grep "os.environ}" src/` | `agent_loop.py:121` | no match |
| `calculate_expression("12 * 1850.0 * 0.035")` | `777.0000000000001` | `777.0` |
| `9**9**9`, dunder, `__import__` | Blocked | Still blocked (no regression) |

## 7. End-to-end agent run

**Prompt:** "How many units of SKU-90210 are in our Seattle warehouse? What's the current weather in Seattle? And what is a 3.5% insurance premium on order #4492's total value (quantity × unit price)?"

| Turn | Tool calls | Pattern |
|---|---|---|
| 1 | `query_database` (inventory) + `get_current_weather("Seattle")` + `query_database` (order #4492) | Parallel (3 calls in one turn) |
| 2 | `query_database` (unit price of SKU-90210) | Chained (needed the SKU from turn 1) |
| 3 | `calculate_expression("12 * 1850.0 * 0.035")` | Chained |
| 4 | Text answer: 42 units, 8.9 °C overcast, premium ≈ $777.00 | Loop ended under `max_turns=5` |

This run also confirmed fix #3: the server worked normally with the minimal environment and no API key.
