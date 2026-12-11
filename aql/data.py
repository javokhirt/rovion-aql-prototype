"""Data sources for learning the twin.

Standard columns used everywhere:
    T_in    inside air temperature, °C
    T_out   outside air temperature, °C
    u       heating input (pipe minus air temperature in K, or heater power)
    I       global solar radiation, W/m2
    vent    vent opening, 0..1
    screen  energy screen closed, 0..1
    lamp    grow lights on, 0..1
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

STD = ["T_in", "T_out", "u", "I", "vent", "screen", "lamp"]


def to_grid(df: pd.DataFrame, dt_s: int) -> pd.DataFrame:
    """Average onto a fixed time grid and fill short gaps (up to 1 hour)."""
    df = df.sort_index()
    rule = f"{int(dt_s)}s"
    g = df[[c for c in STD if c in df]].resample(rule).mean()
    limit = max(1, int(3600 / dt_s))
    g = g.interpolate(limit=limit, limit_area="inside")
    for c in STD:
        if c not in g:
            g[c] = 0.0
    return g[STD]


# ---------------------------------------------------------------------------
# 1) Synthetic greenhouse, clearly labeled. Used only so the app runs offline.
#    Hidden truth is a TWO node model (air + thermal mass) the twin does not
#    know about, so learning it is a fair test, not a copy of itself.
# ---------------------------------------------------------------------------
def make_synthetic(days: int = 21, dt_s: int = 900, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sub = 60.0                                   # integration step, s
    n_sub = int(days * 86400 / sub)
    t = pd.date_range("2026-01-05", periods=n_sub, freq=f"{int(sub)}s")
    hours = (t.hour + t.minute / 60.0).to_numpy()
    day_idx = (np.arange(n_sub) * sub // 86400).astype(int)

    # weather: drifting daily mean with two cold fronts, diurnal swing, cloudy days
    daily_mean = np.cumsum(rng.normal(0, 1.6, days + 1)) * 0.6 + 2.0
    daily_mean[6:9] -= 7.0
    daily_mean[15:17] -= 5.0
    base = np.interp(np.arange(n_sub) * sub / 86400, np.arange(days + 1), daily_mean)
    T_out = base + 4.5 * np.sin(2 * np.pi * (hours - 9.0) / 24.0) + rng.normal(0, 0.25, n_sub)
    cloud = np.clip(rng.uniform(0.15, 1.0, days + 1), 0, 1)[day_idx]
    sun_shape = np.clip(np.sin(np.pi * (hours - 7.5) / 9.0), 0, None)
    I = 430.0 * sun_shape * cloud

    # hidden physics (per m2 floor)
    C_a, C_m = 3.5e4, 2.5e5          # J/(m2 K)
    UA_out, UA_am, UA_g = 6.5, 9.0, 1.2
    h_pipe = 5.0                     # W/(m2 K) of pipe minus air temperature
    G_v = 18.0
    T_g = 12.0
    Ta, Tm = 17.0, 16.0
    rows = np.empty((n_sub, 7))
    for k in range(n_sub):
        night = I[k] < 10.0
        sp = 16.0 if night else 18.0
        u = float(np.clip(8.0 * (sp - Ta), 0.0, 50.0))          # grower's climate computer
        scr = 1.0 if night else 0.0
        v = float(np.clip((Ta - 24.0) / 4.0, 0.0, 1.0))
        q_out = UA_out * (1 - 0.45 * scr) * (T_out[k] - Ta)
        dTa = (UA_am * (Tm - Ta) + q_out + h_pipe * u + 0.18 * I[k] - G_v * v * (Ta - T_out[k])) / C_a
        dTm = (UA_am * (Ta - Tm) + 0.30 * I[k] + UA_g * (T_g - Tm)) / C_m
        rows[k] = (Ta, T_out[k], u, I[k], v, scr, 0.0)
        Ta += dTa * sub
        Tm += dTm * sub
    df = pd.DataFrame(rows, index=t, columns=STD)
    df["T_in"] += rng.normal(0, 0.08, n_sub)                       # sensor noise
    return to_grid(df, dt_s)


# ---------------------------------------------------------------------------
# 2) Real greenhouse data: Autonomous Greenhouse Challenge, 2nd edition (2019),
#    Wageningen University & Research, CC0. Download the zip from
#    https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7
#    and point this at the unzipped folder.
# ---------------------------------------------------------------------------
def _find(folder: str, name: str, prefer: str | None = None) -> str | None:
    hits = [p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
            if os.path.basename(p).lower() == name.lower()]
    if prefer:
        pref = [p for p in hits if prefer.lower() in p.lower()]
        if pref:
            return pref[0]
    return hits[0] if hits else None


def _col(df: pd.DataFrame, *names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return pd.to_numeric(df[low[n.lower()]], errors="coerce")
    return None


def _time_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    c = df.columns[0]
    raw = pd.to_numeric(df[c], errors="coerce")
    if raw.notna().mean() > 0.9:          # Excel serial days, as in the AGC files
        return pd.to_datetime(raw, unit="D", origin="1899-12-30").dt.round("min")
    return pd.to_datetime(df[c], errors="coerce").dt.round("min")


def resolve_dataset(path: str) -> str:
    """Accept the unzipped folder, or the downloaded .7z / .zip itself (extracted once, next to it)."""
    path = os.path.expanduser(path.strip().strip('"').strip("'"))
    if os.path.isdir(path):
        return path
    low = path.lower()
    if os.path.isfile(path) and (low.endswith(".7z") or low.endswith(".zip")):
        out = os.path.splitext(path)[0] + "_extracted"
        if not os.path.isdir(out) or not os.listdir(out):
            os.makedirs(out, exist_ok=True)
            if low.endswith(".zip"):
                import zipfile
                with zipfile.ZipFile(path) as z:
                    z.extractall(out)
            else:
                try:
                    import py7zr
                except ImportError as e:
                    raise RuntimeError("To open .7z files: pip install py7zr") from e
                with py7zr.SevenZipFile(path, "r") as z:
                    z.extractall(out)
        return out
    return path


def agc_teams(folder: str) -> list[str]:
    folder = resolve_dataset(folder) if folder else folder
    paths = glob.glob(os.path.join(folder, "**", "GreenhouseClimate.csv"), recursive=True)
    paths += glob.glob(os.path.join(folder, "**", "greenhouseclimate.csv"), recursive=True)
    return sorted({os.path.basename(os.path.dirname(p)) for p in paths})


def load_agc(folder: str, team: str = "Reference", dt_s: int = 900) -> pd.DataFrame:
    folder = resolve_dataset(folder)
    gh_path = _find(folder, "GreenhouseClimate.csv", prefer=team)
    wx_path = _find(folder, "Weather.csv")
    if not gh_path or not wx_path:
        raise FileNotFoundError("Could not find GreenhouseClimate.csv and Weather.csv under " + folder)
    gh = pd.read_csv(gh_path, low_memory=False)
    wx = pd.read_csv(wx_path, low_memory=False)
    g = pd.DataFrame(index=_time_index(gh))
    w = pd.DataFrame(index=_time_index(wx))
    Tair = _col(gh, "Tair")
    if Tair is None:
        raise KeyError(f"No Tair column in {gh_path}. Columns: {list(gh.columns)[:25]}")
    g["T_in"] = Tair.to_numpy()
    pipe_low = _col(gh, "PipeLow")
    pipe_grow = _col(gh, "PipeGrow")
    u = np.zeros(len(gh))
    if pipe_low is not None:
        u += np.clip(pipe_low.to_numpy() - Tair.to_numpy(), 0, None)
    if pipe_grow is not None:
        u += np.clip(np.nan_to_num(pipe_grow.to_numpy() - Tair.to_numpy()), 0, None)
    g["u"] = u
    v1, v2 = _col(gh, "VentLee"), _col(gh, "Ventwind", "VentWind")
    if v1 is not None or v2 is not None:
        va = np.nan_to_num(v1.to_numpy()) if v1 is not None else 0.0
        vb = np.nan_to_num(v2.to_numpy()) if v2 is not None else 0.0
        g["vent"] = (va + vb) / 200.0
    scr = _col(gh, "EnScr")
    if scr is not None:
        g["screen"] = scr.to_numpy() / 100.0
    lamp = _col(gh, "AssimLight")
    if lamp is not None:
        g["lamp"] = lamp.to_numpy() / 100.0
    To, Ig = _col(wx, "Tout"), _col(wx, "Iglob")
    if To is None or Ig is None:
        raise KeyError(f"Weather.csv needs Tout and Iglob. Columns: {list(wx.columns)[:25]}")
    w["T_out"] = To.to_numpy()
    w["I"] = Ig.to_numpy()
    g = g[~g.index.isna()]
    w = w[~w.index.isna()]
    g = g[~g.index.duplicated()].sort_index()
    w = w[~w.index.duplicated()].sort_index()
    df = g.join(w, how="inner")
    df = to_grid(df, dt_s)
    # keep the heating season, where the twin matters most
    heated = df["u"].rolling(int(86400 / dt_s), min_periods=1).mean() > 1.0
    if heated.mean() > 0.2:
        df = df[heated]
        df = to_grid(df, dt_s)
    return df.dropna(subset=["T_in", "T_out", "u", "I"])


def load_agc_weather(folder: str, dt_s: int = 900) -> pd.DataFrame:
    """Outside weather from the AGC dataset (Dec 2019 to May 2020, Bleiswijk NL), on the model's grid."""
    folder = resolve_dataset(folder)
    wx_path = _find(folder, "Weather.csv")
    if not wx_path:
        raise FileNotFoundError("Could not find Weather.csv under " + folder)
    wx = pd.read_csv(wx_path, low_memory=False)
    w = pd.DataFrame(index=_time_index(wx))
    w["T_out"] = _col(wx, "Tout").to_numpy()
    w["I"] = _col(wx, "Iglob").to_numpy()
    w = w[~w.index.isna()]
    w = w[~w.index.duplicated()].sort_index()
    return to_grid(w, dt_s).interpolate(limit_direction="both")


# ---------------------------------------------------------------------------
# 3) Any CSV with a time column and the standard columns (or a sentinel-node log)
# ---------------------------------------------------------------------------
def load_csv(file, dt_s: int = 900, mapping: dict | None = None) -> pd.DataFrame:
    raw = pd.read_csv(file)
    mapping = mapping or {}
    df = pd.DataFrame(index=_time_index(raw))
    for std in STD:
        src = mapping.get(std, std)
        col = _col(raw, src)
        if col is not None:
            df[std] = col.to_numpy()
    missing = [c for c in ["T_in", "T_out", "u", "I"] if c not in df]
    if missing:
        raise KeyError(f"CSV is missing columns {missing}. Found: {list(raw.columns)}")
    return to_grid(df[~df.index.isna()], dt_s).dropna(subset=["T_in", "T_out", "u", "I"])
