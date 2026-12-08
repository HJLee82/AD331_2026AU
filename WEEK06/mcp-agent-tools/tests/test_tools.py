"""Required tests 1-3: each tool works on its own."""
import httpx
import pytest

from src.server.tools import weather
from src.server.tools.calculator import safe_eval
from src.server.tools.database import run_readonly_query


# Test 1: SQL read
def test_sql_read_returns_rows(db_path):
    out = run_readonly_query(
        "SELECT quantity FROM inventory WHERE sku = 'SKU-90210' AND warehouse = 'Seattle'", db_path
    )
    assert "42" in out


# Test 2: weather with Open-Meteo mocked (no real network)
@pytest.mark.asyncio
async def test_weather_with_mocked_open_meteo(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in request.url.host:
            return httpx.Response(200, json={"results": [{
                "name": "Seattle", "latitude": 47.6, "longitude": -122.33,
                "admin1": "Washington", "country": "United States"}]})
        return httpx.Response(200, json={
            "current": {"time": "2026-12-08T00:15", "temperature_2m": 8.9, "relative_humidity_2m": 87,
                        "precipitation": 0.0, "weather_code": 3, "wind_speed_10m": 17.2},
            "current_units": {"temperature_2m": "°C", "relative_humidity_2m": "%",
                              "precipitation": "mm", "wind_speed_10m": "km/h"}})

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", fake_client)
    if hasattr(weather, "AsyncClient"):
        monkeypatch.setattr(weather, "AsyncClient", fake_client)

    out = await weather.fetch_weather("Seattle")
    assert "Seattle" in out and "8.9" in out


# Test 3: math precedence
def test_math_precedence():
    assert safe_eval("2 + 3 * (4 - 1) ** 2") == 29