"""Forecast driven planning (model predictive control) on the learned twin,
a strong baseline to compare against, and the deterministic safety cage.

The AI plans heating for the next 24 h as a linear program:
    minimize   total heating  +  big penalty for going below the crop floor
    subject to the learned twin's physics, the heater's limits and the forecast.
It re-plans every hour with the newest state, like a real controller.

The safety cage sits OUTSIDE the optimizer: if the air gets near the frost
floor, heat goes to full no matter what the plan says. The AI cannot change
the frost floor, so it cannot kill a crop even when it is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class PlanConfig:
    T_low: float = 16.0          # crop floor the AI optimizes against (soft)
    T_high: float = 26.0         # crop ceiling (soft, vents handle it)
    frost: float = 10.0          # deterministic cage, hard
    backoff: float = 0.5         # margin above T_low against forecast error
    u_max: float = 50.0          # heater limit, in units of u
    horizon_h: float = 24.0
    replan_h: float = 1.0
    w_low: float = 1000.0
    w_frost: float = 1e5
    w_high: float = 2.0
    forecast_err_C: float = 1.0  # std of the error between forecast and "true" weather
    seed: int = 1


def screen_schedule(I) -> np.ndarray:
    return (np.asarray(I, float) < 10.0).astype(float)


def solve_mpc(twin, T0: float, T_out, I, avail, cfg: PlanConfig, offset: float = 0.0):
    """One plan. Returns (u_plan, T_plan incl. T0, ok).
    offset: the model error estimated from recent measurements (°C per step), added
    to the twin's prediction. This is the planner's equivalent of a PID's integral term."""
    T_out = np.asarray(T_out, float)
    I = np.asarray(I, float)
    avail = np.asarray(avail, float)
    N = len(T_out)
    a, b, d = twin.affine(T_out, I, vent=0.0, screen=screen_schedule(I), lamp=0.0)
    d = d + offset
    # variables: u[0..N), T[1..N] at N+k, slack_low at 2N+k, slack_high at 3N+k, slack_frost at 4N+k
    nv = 5 * N
    c = np.zeros(nv)
    c[:N] = 1.0
    c[2 * N:3 * N] = cfg.w_low
    c[3 * N:4 * N] = cfg.w_high
    c[4 * N:] = cfg.w_frost
    k = np.arange(N)
    # dynamics: T[k+1] - a[k] T[k] - b u[k] = d[k]   (T[0] is known)
    rows = np.concatenate([k, k, k[1:]])
    cols = np.concatenate([N + k, k, N + k[1:] - 1])
    vals = np.concatenate([np.ones(N), -b * np.ones(N), -a[1:]])
    A_eq = coo_matrix((vals, (rows, cols)), shape=(N, nv)).tocsr()
    b_eq = d.copy()
    b_eq[0] += a[0] * T0
    # floors and ceiling with slacks
    r = np.concatenate([k, k, N + k, N + k, 2 * N + k, 2 * N + k])
    cc = np.concatenate([N + k, 2 * N + k, N + k, 3 * N + k, N + k, 4 * N + k])
    vv = np.concatenate([-np.ones(N), -np.ones(N), np.ones(N), -np.ones(N), -np.ones(N), -np.ones(N)])
    A_ub = coo_matrix((vv, (r, cc)), shape=(3 * N, nv)).tocsr()
    b_ub = np.concatenate([-(cfg.T_low + cfg.backoff) * np.ones(N), cfg.T_high * np.ones(N),
                           -cfg.frost * np.ones(N)])
    bounds = ([(0.0, cfg.u_max * float(x)) for x in avail] + [(None, None)] * N + [(0.0, None)] * (3 * N))
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return avail * cfg.u_max, None, False          # fail safe: heat on
    return res.x[:N], np.concatenate([[T0], res.x[N:2 * N]]), True


# How the simulated greenhouse differs from the AI's own model. Each change is
# chosen to work AGAINST the AI: the house loses more heat, the heater is weaker
# and the sun gives less than the model expects. So the AI plans with an
# imperfect model, as it would in a real greenhouse.
PLANT_MISMATCH = {"loss": 1.15, "heat": 0.90, "sun": 0.80}


def make_plant(twin, mismatch: dict | None = None):
    """A copy of the twin with its parameters shifted by PLANT_MISMATCH.
    The controllers act on this 'real' greenhouse; the AI still plans with the twin."""
    from .twin import ThermalTwin
    mm = PLANT_MISMATCH if mismatch is None else mismatch
    theta = {k: v * mm.get(k, 1.0) for k, v in twin.theta.items()}
    return ThermalTwin(twin.dt_s, theta, twin.u_label)


def make_truth(fc: pd.DataFrame, cfg: PlanConfig):
    """The weather that 'really' happens: forecast plus a realistic, slowly
    drifting error. Both controllers face the same truth."""
    rng = np.random.default_rng(cfg.seed)
    n = len(fc)
    e = np.zeros(n)
    rho = 0.98
    sd = cfg.forecast_err_C * np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + rng.normal(0, sd)
    T_true = fc["T_out"].to_numpy(float) + e
    I_true = fc["I"].to_numpy(float) * np.clip(1 + rng.normal(0, 0.15, n), 0.5, 1.3)
    return T_true, I_true


def run_closed_loop(twin, T0, fc, cfg: PlanConfig, policy: str, n_eval: int,
                    avail=None, truth=None, Tsp=None, plant=None):
    """policy: 'ai' (MPC), 'pi' (well tuned PI controller) or 'onoff' (thermostat).
    plant: the greenhouse that is actually simulated. Defaults to the twin itself
    (a perfect model); the app passes make_plant(twin) so the AI's model is imperfect."""
    dt = twin.dt_s
    n_all = len(fc)
    H = int(round(cfg.horizon_h * 3600 / dt))
    R = max(1, int(round(cfg.replan_h * 3600 / dt)))
    T_fc, I_fc = fc["T_out"].to_numpy(float), fc["I"].to_numpy(float)
    avail = np.ones(n_all) if avail is None else np.asarray(avail, float)
    T_true, I_true = truth if truth is not None else (T_fc, I_fc)
    plant = twin if plant is None else plant
    Tsp = cfg.T_low + cfg.backoff if Tsp is None else Tsp
    Kp = cfg.u_max / 2.0                  # full heat at 2 K below set point
    Ti_steps = 4 * 3600 / dt              # integral time 4 h
    integ, heating = 0.0, False
    if policy == "pi":   # bumpless start: begin at the heat that holds the set point now
        a0, b0, d0 = twin.affine(T_fc[0], I_fc[0], vent=0.0, screen=float(I_fc[0] < 10.0))
        u_ss = float(np.clip((Tsp - float(a0) * Tsp - float(d0)) / max(float(b0), 1e-9), 0.0, cfg.u_max))
        integ = Ti_steps * (u_ss / Kp - (Tsp - float(T0)))
    T, plan, plan_k, first_plan = float(T0), None, 0, None
    offset, T_pred = 0.0, None          # AI: running estimate of the model's error
    rec = []
    for k in range(n_eval):
        umax_k = cfg.u_max * avail[k]
        if policy == "ai":
            if T_pred is not None:      # compare what the model predicted with what was measured
                offset = 0.9 * offset + 0.1 * (T - T_pred)
            if plan is None or k - plan_k >= R:
                h = min(H, n_all - k)
                u_plan, T_plan, ok = solve_mpc(twin, T, T_fc[k:k + h], I_fc[k:k + h], avail[k:k + h], cfg,
                                               offset=offset)
                plan, plan_k = u_plan, k
                if first_plan is None:
                    first_plan = (fc.index[k:k + h], u_plan.copy(), T_plan)
            u = float(plan[k - plan_k])
        elif policy == "pi":
            err = Tsp - T
            u_raw = Kp * (err + integ / Ti_steps)
            u = float(np.clip(u_raw, 0.0, umax_k))
            # anti windup (clamping): stop integrating while saturated in the same direction
            if (u_raw > 0.0 or err > 0.0) and (u_raw < umax_k or err < 0.0):
                integ = float(np.clip(integ + err, -Ti_steps * 2.0, Ti_steps * 2.0))
        else:  # on/off thermostat, 1 K band around the set point
            if T < Tsp - 0.5:
                heating = True
            elif T > Tsp + 0.5:
                heating = False
            u = umax_k if heating else 0.0
        caged = False
        if T < cfg.frost + 0.5 and u < umax_k - 1e-9:       # the cage: deterministic, not learned
            u, caged = umax_k, True
        vent = float(np.clip((T - cfg.T_high) / 3.0, 0.0, 1.0))
        scr = 1.0 if I_true[k] < 10.0 else 0.0
        rec.append((T, u, caged, vent, scr))
        if policy == "ai":              # the model's one step prediction, from measured weather
            T_pred = float(twin.step(T, T_true[k], u, I_true[k], vent=vent, screen=scr)) + offset
        T = float(plant.step(T, T_true[k], u, I_true[k], vent=vent, screen=scr))
    log = pd.DataFrame(rec, columns=["T_in", "u", "caged", "vent", "screen"], index=fc.index[:n_eval])
    return log, first_plan


def tune_setpoint(twin, T0, fc, cfg, policy, n_eval, truth, target=None, plant=None):
    """Give the baseline its best shot: the lowest set point whose coldest moment
    is no lower than `target`. Pass the AI's own coldest moment as target, so both
    controllers run with exactly the same safety margin."""
    target = cfg.T_low + cfg.backoff if target is None else float(target)
    lo, hi = target - 1.0, target + 6.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        log, _ = run_closed_loop(twin, T0, fc, cfg, policy, n_eval, truth=truth, Tsp=mid, plant=plant)
        if log["T_in"].min() >= target - 0.02:
            hi = mid
        else:
            lo = mid
    return hi


def metrics(log: pd.DataFrame, cfg: PlanConfig, dt_s: float, w_per_unit: float | None):
    T, u = log["T_in"].to_numpy(), log["u"].to_numpy()
    h = dt_s / 3600.0
    m = {
        "heating (unit·h)": float(u.sum() * h),
        "coldest °C": float(T.min()),
        "warmest °C": float(T.max()),
        "temperature spread (std) °C": float(T.std()),
        "hours below crop floor": float((T < cfg.T_low).sum() * h),
        "cold stress (°C·h below floor)": float(np.clip(cfg.T_low - T, 0, None).sum() * h),
        "frost cage activations": int(log["caged"].sum()),
    }
    if w_per_unit:
        m["heating (kWh/m²)"] = float(u.sum() * h * w_per_unit / 1000.0)
    return m


def supply_cut_mask(fc: pd.DataFrame, n_eval: int, hours=(1, 6)) -> np.ndarray:
    """Gas or power cut during the coldest night in the window (announced ahead)."""
    idx = fc.index[:n_eval]
    coldest = fc["T_out"].iloc[:n_eval].idxmin()
    night = coldest.normalize()
    start, end = night + pd.Timedelta(hours=hours[0]), night + pd.Timedelta(hours=hours[1])
    if coldest.hour >= 18:
        start += pd.Timedelta(days=1)
        end += pd.Timedelta(days=1)
    avail = np.ones(len(fc))
    avail[(fc.index >= start) & (fc.index < end)] = 0.0
    return avail


def window_study(twin, weather: pd.DataFrame, cfg: PlanConfig, policy: str, eval_h: float = 48,
                 first="2019-12-20 18:00", last="2020-02-25 18:00", every_days: int = 5, T0: float = 17.0):
    """Repeat the fair comparison over many real winter weather windows, so the
    result is not one lucky forecast. Each window: the real weather is the
    forecast, the 'true' weather adds forecast error, the simulated greenhouse
    differs from the AI's model, and the baseline gets the AI's own safety margin."""
    dt = twin.dt_s
    n = int(eval_h * 3600 / dt)
    need = n + int(cfg.horizon_h * 3600 / dt) + 8
    plant = make_plant(twin)
    rows = []
    for start in pd.date_range(first, last, freq=f"{every_days}D"):
        fc = weather.loc[start:].iloc[:need]
        if len(fc) < need or fc[["T_out", "I"]].isna().any().any():
            continue
        truth = make_truth(fc, cfg)
        ai, _ = run_closed_loop(twin, T0, fc, cfg, "ai", n, truth=truth, plant=plant)
        sp = tune_setpoint(twin, T0, fc, cfg, policy, n, truth, target=float(ai["T_in"].min()), plant=plant)
        base, _ = run_closed_loop(twin, T0, fc, cfg, policy, n, truth=truth, Tsp=sp, plant=plant)
        ma, mb = metrics(ai, cfg, dt, None), metrics(base, cfg, dt, None)
        rows.append({
            "window start": start.strftime("%Y-%m-%d"),
            "outside °C (min to max)": f"{fc['T_out'].iloc[:n].min():.1f} to {fc['T_out'].iloc[:n].max():.1f}",
            "AI heat vs baseline %": round(100 * (ma["heating (unit·h)"] / mb["heating (unit·h)"] - 1), 1),
            "spread °C, AI": round(ma["temperature spread (std) °C"], 2),
            "spread °C, baseline": round(mb["temperature spread (std) °C"], 2),
            "cold stress °C·h, AI": round(ma["cold stress (°C·h below floor)"], 2),
            "cold stress °C·h, baseline": round(mb["cold stress (°C·h below floor)"], 2),
        })
    return pd.DataFrame(rows)
