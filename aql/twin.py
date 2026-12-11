"""Gray box thermal twin of one greenhouse, learned from its own data.

Physics, one air node, per square meter of floor:

    C dT/dt = UA (T_out - T) + heating + solar - vent losses + screen savings + lamps

Discretized at the data step, the temperature change per step is LINEAR in the
unknown parameters, so they can be learned with bounded least squares:

    T[k+1] - T[k] = loss   * (T_out - T)
                  + heat   * u                 (u = heating input, e.g. pipe minus air temperature)
                  + sun    * I                 (I = global radiation, W/m2)
                  - vent   * v * (T - T_out)   (v = vent opening 0..1)
                  + screen * s * (T - T_out)   (s = energy screen closed 0..1, cuts the loss)
                  + lamp   * L                 (L = grow lights on 0..1)
                  + bias

Why gray box and not a black box: a new site gives us weeks of data, not years,
and every parameter here has a physical meaning a grower or a controls engineer
can check. That is what makes it safe to plan with.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

PARAMS = ["loss", "heat", "sun", "vent", "screen", "lamp", "bias"]


@dataclass
class ThermalTwin:
    dt_s: float
    theta: dict
    u_label: str = "heating input"
    fit_report: dict = field(default_factory=dict)

    # ---- dynamics -------------------------------------------------------
    def step(self, T, T_out, u, I, vent=0.0, screen=0.0, lamp=0.0):
        th = self.theta
        dT = (th["loss"] * (T_out - T) + th["heat"] * u + th["sun"] * I
              - th["vent"] * vent * (T - T_out) + th["screen"] * screen * (T - T_out)
              + th["lamp"] * lamp + th["bias"])
        return T + dT

    def affine(self, T_out, I, vent=0.0, screen=0.0, lamp=0.0):
        """Coefficients so that T[k+1] = a[k] * T[k] + b * u[k] + d[k]."""
        th = self.theta
        T_out = np.asarray(T_out, float)
        I = np.asarray(I, float)
        vent = np.broadcast_to(np.asarray(vent, float), T_out.shape)
        screen = np.broadcast_to(np.asarray(screen, float), T_out.shape)
        lamp = np.broadcast_to(np.asarray(lamp, float), T_out.shape)
        k_out = th["loss"] + th["vent"] * vent - th["screen"] * screen
        a = 1.0 - k_out
        d = k_out * T_out + th["sun"] * I + th["lamp"] * lamp + th["bias"]
        return a, th["heat"], d

    def free_run(self, T0, df: pd.DataFrame) -> np.ndarray:
        """Simulate forward with the measured inputs only (no peeking at T_in)."""
        n = len(df)
        out = np.empty(n)
        T = T0
        cols = {c: df[c].to_numpy(float) if c in df else np.zeros(n)
                for c in ["T_out", "u", "I", "vent", "screen", "lamp"]}
        for k in range(n):
            out[k] = T
            T = self.step(T, cols["T_out"][k], cols["u"][k], cols["I"][k],
                          cols["vent"][k], cols["screen"][k], cols["lamp"][k])
        return out

    # ---- plain language -------------------------------------------------
    def describe(self) -> list[dict]:
        th, dt = self.theta, self.dt_s
        per_h = 3600.0 / dt
        rows = []
        loss = max(th["loss"], 1e-9)
        tau_h = dt / -np.log(max(1e-9, 1 - loss)) / 3600.0
        rows.append({"what the AI learned": "Heat loss to outside",
                     "value": f"half life {np.log(2) * tau_h:.1f} h",
                     "meaning": "With heating off, the inside to outside temperature gap halves in this time."})
        rows.append({"what the AI learned": "Heating effect",
                     "value": f"{th['heat'] * per_h:.3f} °C/h per unit",
                     "meaning": f"How fast one unit of {self.u_label} warms the air."})
        rows.append({"what the AI learned": "Solar gain",
                     "value": f"{th['sun'] * 100 * per_h:.2f} °C/h per 100 W/m²",
                     "meaning": "Free heat from the sun. This is why the AI stops heating early on sunny mornings."})
        if th["screen"] > 1e-9:
            rows.append({"what the AI learned": "Energy screen",
                         "value": f"cuts loss by {min(100.0, 100 * th['screen'] / loss):.0f}%",
                         "meaning": "How much a closed screen reduces night heat loss."})
        if th["vent"] > 1e-9:
            rows.append({"what the AI learned": "Vents",
                         "value": f"{th['vent'] / loss:.1f}x base loss when fully open",
                         "meaning": "Extra heat lost through open windows."})
        if th["lamp"] > 1e-9:
            rows.append({"what the AI learned": "Grow lights",
                         "value": f"{th['lamp'] * per_h:.2f} °C/h when on",
                         "meaning": "Heat released by the lamps."})
        return rows


def _design(df: pd.DataFrame):
    n = len(df)
    get = lambda c: df[c].to_numpy(float) if c in df else np.zeros(n)
    T, To, u, I = get("T_in"), get("T_out"), get("u"), get("I")
    v, s, L = get("vent"), get("screen"), get("lamp")
    X = np.column_stack([
        (To - T)[:-1], u[:-1], I[:-1], (-(v * (T - To)))[:-1],
        (s * (T - To))[:-1], L[:-1], np.ones(n - 1)])
    y = T[1:] - T[:-1]
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X, y, ok


def fit_twin(df: pd.DataFrame, dt_s: float, train_frac: float = 0.75,
             u_label: str = "heating input") -> ThermalTwin:
    """Learn the twin on the first part of the data, validate on the rest."""
    df = df.reset_index(drop=True)
    X, y, ok = _design(df)
    n_rows = len(y)
    split = int(n_rows * train_frac)
    tr = np.zeros(n_rows, bool)
    tr[:split] = True
    tr &= ok
    lb = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5])
    ub = np.array([0.9, np.inf, np.inf, np.inf, np.inf, np.inf, 0.5])
    # a feature that never moves in the training data cannot be learned: pin it to zero
    for j in range(6):
        if np.nanmax(np.abs(X[tr, j])) < 1e-9:
            ub[j] = 1e-12
    res = lsq_linear(X[tr], y[tr], bounds=(lb, ub), method="bvls")
    theta = dict(zip(PARAMS, map(float, res.x)))
    twin = ThermalTwin(dt_s=dt_s, theta=theta, u_label=u_label)

    # one step error on held out rows
    va = (~tr) & ok
    va[:split] = False
    one_step = float(np.sqrt(np.mean((X[va] @ res.x - y[va]) ** 2))) if va.any() else float("nan")

    # 24 hour free runs on held out data: the honest test for a planning model
    win = int(round(24 * 3600 / dt_s))
    errs, windows = [], []
    for start in range(split, len(df) - win, win):
        seg = df.iloc[start:start + win]
        if seg[["T_in", "T_out", "u", "I"]].isna().any().any():
            continue
        sim = twin.free_run(float(seg["T_in"].iloc[0]), seg)
        e = sim - seg["T_in"].to_numpy(float)
        errs.append(e)
        windows.append((start, sim))
    if errs:
        allerr = np.concatenate(errs)
        rmse24 = float(np.sqrt(np.mean(allerr ** 2)))
        mae24 = float(np.mean(np.abs(allerr)))
    else:
        rmse24 = mae24 = float("nan")
    twin.fit_report = {
        "rows_train": int(tr.sum()), "rows_valid": int(va.sum()),
        "one_step_rmse_C": one_step, "freerun24_rmse_C": rmse24, "freerun24_mae_C": mae24,
        "n_windows": len(windows), "windows": windows, "split_index": split,
    }
    return twin
