"""Weather forecast for the site. Live from Open-Meteo (free, no key), with an
offline sample so a demo never dies on bad Wi-Fi. The sample is labeled."""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

SITES = {
    "Tashkent, Uzbekistan": (41.311, 69.280),
    "Fergana, Uzbekistan": (40.384, 71.786),
    "Harrisburg, Pennsylvania": (40.273, -76.884),
    "Bleiswijk, Netherlands (data site)": (52.032, 4.531),
}


def fetch_forecast(lat: float, lon: float, hours: int = 72, dt_s: int = 900,
                   timeout: float = 10.0):
    """Hourly 2 m temperature and shortwave radiation, interpolated to dt_s.
    Returns (DataFrame[T_out, I], label)."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": lat, "longitude": lon,
                "hourly": "temperature_2m,shortwave_radiation",
                "forecast_days": 5, "timezone": "auto"},
        timeout=timeout)
    r.raise_for_status()
    j = r.json()
    idx = pd.to_datetime(j["hourly"]["time"])
    df = pd.DataFrame({"T_out": j["hourly"]["temperature_2m"],
                       "I": j["hourly"]["shortwave_radiation"]}, index=idx).astype(float)
    now_local = (pd.Timestamp.now(tz="UTC").tz_localize(None)
                 + pd.Timedelta(seconds=int(j.get("utc_offset_seconds", 0)))).floor("h")
    df = df[df.index >= now_local].iloc[: hours + 1]
    grid = df.resample(f"{int(dt_s)}s").interpolate()
    grid["I"] = grid["I"].clip(lower=0)
    tz = j.get("timezone_abbreviation") or j.get("timezone", "")
    label = f"Live forecast, Open-Meteo, fetched {now_local:%Y-%m-%d %H:%M} local time ({tz})"
    return grid.iloc[: int(hours * 3600 / dt_s)], label


def sample_forecast(hours: int = 72, dt_s: int = 900, start: str | None = None,
                    cold_night: float = -7.0):
    """Offline sample: a sunny cold spell with one hard night. Labeled as a sample."""
    start = pd.Timestamp(start) if start else pd.Timestamp.now().floor("h")
    n = int(hours * 3600 / dt_s)
    t = pd.date_range(start, periods=n, freq=f"{int(dt_s)}s")
    h = (t.hour + t.minute / 60.0).to_numpy()
    # centre the cold snap on the first 05:00 that is at least 18 h away
    snap = (start + pd.Timedelta(hours=18)).normalize() + pd.Timedelta(hours=5)
    if snap < start + pd.Timedelta(hours=18):
        snap += pd.Timedelta(days=1)
    dh = ((t - snap).total_seconds() / 3600.0).to_numpy()
    T = 2.0 + 5.0 * np.sin(2 * np.pi * (h - 9.0) / 24.0)
    base_at_5am = 2.0 + 5.0 * np.sin(2 * np.pi * (5.0 - 9.0) / 24.0)
    T = T - max(0.0, base_at_5am - cold_night) * np.exp(-(dh / 8.0) ** 2)
    I = 420.0 * np.clip(np.sin(np.pi * (h - 7.5) / 9.0), 0, None)
    df = pd.DataFrame({"T_out": T, "I": I}, index=t)
    return df, "Offline sample forecast (not live data)"


def get_forecast(site: str | None = None, lat: float | None = None, lon: float | None = None,
                 hours: int = 72, dt_s: int = 900, live: bool = True):
    if site and site in SITES:
        lat, lon = SITES[site]
    if live and lat is not None:
        try:
            return fetch_forecast(lat, lon, hours, dt_s)
        except Exception as e:  # noqa: BLE001  (network, rate limit, bad JSON)
            df, label = sample_forecast(hours, dt_s)
            return df, f"{label}. Live fetch failed: {type(e).__name__}"
    return sample_forecast(hours, dt_s)
