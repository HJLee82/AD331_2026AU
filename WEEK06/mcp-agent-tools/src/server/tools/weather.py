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
