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
