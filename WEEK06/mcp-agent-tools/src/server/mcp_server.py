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
        result = safe_eval(expression)
        return str(round(result, 10)) if isinstance(result, float) else str(result)
    except Exception as exc:
        logger.warning("calculate_expression failed: %s", exc)
        return format_error(exc)


if __name__ == "__main__":
    mcp.run(transport="stdio")
