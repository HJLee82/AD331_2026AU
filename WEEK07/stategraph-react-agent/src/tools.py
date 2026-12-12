"""Tool catalog. All tools return deterministic fake data (no side effects).

Sensitive tools carry ``metadata={"is_sensitive": True}`` and are routed through the
human approval gate before execution.
"""

from __future__ import annotations

from typing import Any, Final

from langchain_core.tools import BaseTool, tool

SENSITIVE_KEY: Final = "is_sensitive"

_SERVICE_METRICS: Final[dict[str, dict[str, Any]]] = {
    "auth-service": {"error_rate_pct": 7.2, "p99_latency_ms": 840, "rps": 1250, "replicas": 3},
    "payments-service": {"error_rate_pct": 0.4, "p99_latency_ms": 210, "rps": 430, "replicas": 4},
    "search-service": {"error_rate_pct": 1.1, "p99_latency_ms": 390, "rps": 2100, "replicas": 6},
}

_BILLING_BALANCES: Final[dict[str, float]] = {
    "ACC-1001": 12_450.75,
    "ACC-2002": 310.00,
    "ACC-3003": 98_000.00,
}


# --------------------------------------------------------------------------- safe tools
@tool
def query_service_metrics(service_name: str) -> dict[str, Any]:
    """Return current health metrics (error rate, p99 latency, RPS, replicas) for a service."""
    metrics = _SERVICE_METRICS.get(service_name)
    if metrics is None:
        return {"service_name": service_name, "status": "UNKNOWN_SERVICE"}
    status = "DEGRADED" if metrics["error_rate_pct"] > 5.0 else "HEALTHY"
    return {"service_name": service_name, "status": status, **metrics}


@tool
def check_billing_balance(account_id: str) -> dict[str, Any]:
    """Return the current billing balance (USD) for an account."""
    balance = _BILLING_BALANCES.get(account_id)
    if balance is None:
        return {"account_id": account_id, "status": "ACCOUNT_NOT_FOUND"}
    return {"account_id": account_id, "balance_usd": balance, "currency": "USD"}


# ---------------------------------------------------------------------- sensitive tools
@tool
def scale_kubernetes_cluster(service_name: str, replica_count: int) -> dict[str, Any]:
    """Scale a Kubernetes deployment to the given replica count. REQUIRES HUMAN APPROVAL."""
    if not 0 <= replica_count <= 50:
        return {"status": "REJECTED_BY_POLICY", "reason": "replica_count must be within [0, 50]"}
    previous = _SERVICE_METRICS.get(service_name, {}).get("replicas", 0)
    return {
        "status": "SCALED",
        "service_name": service_name,
        "previous_replicas": previous,
        "replica_count": replica_count,
    }


@tool
def execute_wire_transfer(recipient_id: str, amount_usd: float) -> dict[str, Any]:
    """Send a wire transfer in USD to a recipient. REQUIRES HUMAN APPROVAL."""
    if amount_usd <= 0:
        return {"status": "REJECTED_BY_POLICY", "reason": "amount_usd must be positive"}
    return {
        "status": "COMPLETED",
        "recipient_id": recipient_id,
        "amount_usd": round(amount_usd, 2),
        "confirmation_id": f"WT-{recipient_id}-{int(round(amount_usd * 100))}",
    }

# ------------------------------------------------------------------ demo: failing tool
@tool
def query_legacy_billing_api(endpoint: str) -> dict[str, Any]:
    """Query the legacy billing API. It is currently down and ALWAYS fails.

    Used only to demonstrate the circuit breaker (UI toggle + tests). Not bound to the LLM by default.
    """
    raise ConnectionError(f"legacy billing API unavailable (HTTP 503) for {endpoint}")

for _sensitive in (scale_kubernetes_cluster, execute_wire_transfer):
    _sensitive.metadata = {**(_sensitive.metadata or {}), SENSITIVE_KEY: True}

# ----------------------------------------------------------------------------- registry
SAFE_TOOLS: Final[list[BaseTool]] = [query_service_metrics, check_billing_balance]
SENSITIVE_TOOLS: Final[list[BaseTool]] = [scale_kubernetes_cluster, execute_wire_transfer]
ALL_TOOLS: Final[list[BaseTool]] = [*SAFE_TOOLS, *SENSITIVE_TOOLS]
FAILING_DEMO_TOOL: Final[BaseTool] = query_legacy_billing_api
TOOL_REGISTRY: Final[dict[str, BaseTool]] = {t.name: t for t in [*ALL_TOOLS, FAILING_DEMO_TOOL]}


def is_sensitive(tool_name: str) -> bool:
    """True if the tool is tagged sensitive. Unknown tools are treated as sensitive (fail closed)."""
    registered = TOOL_REGISTRY.get(tool_name)
    if registered is None:
        return True
    return bool((registered.metadata or {}).get(SENSITIVE_KEY, False))
