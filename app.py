"""Rovion Aql prototype dashboard.   Run:  streamlit run app.py"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from aql import data, explain as ex, planner as pl, sensor, twin as tw, weather as wx

DT = 900                      # 15 minute steps
EVAL_H = 48                   # hours the controllers are compared over
NAVY, BLUE, GREY, RED, GREEN = "#000D2E", "#0A4FF0", "#8A94A6", "#D64545", "#1F9D55"

st.set_page_config(page_title="Rovion Aql prototype", layout="wide")

# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## Rovion Aql")
st.sidebar.caption("Autonomous greenhouse climate control · prototype")
src = st.sidebar.radio("Learn from", ["Synthetic demo greenhouse",
                                      "Real greenhouse data (AGC 2019, CC0)",
                                      "Upload CSV"])
folder, team, upload = "", "Reference", None
if src.startswith("Real"):
    folder = st.sidebar.text_input("Unzipped dataset folder", value=os.getenv("AGC_DIR", ""))
    teams = data.agc_teams(folder) if folder and os.path.exists(os.path.expanduser(folder.strip())) else []
    team = st.sidebar.selectbox("Greenhouse compartment", teams or ["Reference"])
elif src.startswith("Upload"):
    upload = st.sidebar.file_uploader("CSV: time, T_in, T_out, u, I (+ vent, screen, lamp)", type="csv")

site = st.sidebar.selectbox("Forecast for", list(wx.SITES))
live = st.sidebar.toggle("Live forecast (Open-Meteo)", value=True)
st.sidebar.markdown("**Crop limits**")
T_low = st.sidebar.slider("Crop floor °C", 8.0, 22.0, 16.0, 0.5)
T_high = st.sidebar.slider("Crop ceiling °C", 20.0, 32.0, 26.0, 0.5)
frost = st.sidebar.slider("Frost floor °C (locked for the AI)", 2.0, 14.0, 10.0, 0.5)
scenario = st.sidebar.radio("Scenario", ["Normal supply", "Gas cut on the coldest night"])
base_kind = st.sidebar.selectbox("Compare against",
                                 ["Well tuned PI controller (strong baseline)",
                                  "On/off thermostat (typical in older houses)"])
w_unit = st.sidebar.number_input("Watts per m² per unit of heating input (estimate)", 0.0, 50.0, 5.0, 0.5)
use_llm = st.sidebar.toggle("Phrase messages with an LLM", value=ex.llm_available(),
                            help="Put a key in the .env file, then restart. ANTHROPIC_API_KEY, or "
                                 "AQL_LLM_BASE_URL + AQL_LLM_API_KEY + AQL_LLM_MODEL. "
                                 "Every number is checked by the number guard.")
st.sidebar.caption("LLM: key found" if ex.llm_available() else "LLM: no key yet, the template is used")
st.sidebar.caption("Telegram: ready" if ex.telegram_ready() else "Telegram: add the bot token and chat id to .env")


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner="Loading greenhouse data...")
def get_data(src, folder, team, upload_bytes):
    if src.startswith("Real"):
        return data.load_agc(folder, team, DT), (
            f"Real data: Autonomous Greenhouse Challenge 2019, compartment '{team}', "
            "Wageningen University & Research, Bleiswijk NL (CC0)")
    if src.startswith("Upload"):
        return data.load_csv(io.BytesIO(upload_bytes), DT), "Uploaded data"
    return data.make_synthetic(days=21, dt_s=DT), "Synthetic greenhouse (generated, not real data)"


@st.cache_data(show_spinner="Learning this greenhouse...")
def get_twin(df):
    return tw.fit_twin(df, DT, u_label="heating input")


@st.cache_data(ttl=1800, show_spinner="Reading the forecast...")
def get_fc(site, live):
    return wx.get_forecast(site=site, hours=EVAL_H + 26, dt_s=DT, live=live)


@st.cache_data(show_spinner="Planning and simulating both controllers...")
def get_runs(theta, u_max, T0, fc, T_low, T_high, frost, cut, base_policy):
    twin = tw.ThermalTwin(DT, dict(theta))
    cfg = pl.PlanConfig(T_low=T_low, T_high=T_high, frost=frost, u_max=u_max)
    n_eval = int(EVAL_H * 3600 / DT)
    truth = pl.make_truth(fc, cfg)
    avail = pl.supply_cut_mask(fc, n_eval) if cut else None
    plant = pl.make_plant(twin)          # the simulated greenhouse differs from the AI's model
    ai_norm, _ = pl.run_closed_loop(twin, T0, fc, cfg, "ai", n_eval, truth=truth, plant=plant)
    target = float(ai_norm["T_in"].min())            # the AI's real safety margin, normal supply
    sp = pl.tune_setpoint(twin, T0, fc, cfg, base_policy, n_eval, truth, target=target, plant=plant)
    ai = ai_norm if avail is None else pl.run_closed_loop(twin, T0, fc, cfg, "ai", n_eval, avail=avail,
                                                          truth=truth, plant=plant)[0]
    base, _ = pl.run_closed_loop(twin, T0, fc, cfg, base_policy, n_eval, avail=avail, truth=truth, Tsp=sp,
                                 plant=plant)
    return ai, base, avail, sp, cfg


@st.cache_data(show_spinner="Running the winter check on real weather...")
def get_study(folder, theta, u_max, T_low, T_high, frost, base_policy):
    weather = data.load_agc_weather(folder, DT)
    twin = tw.ThermalTwin(DT, dict(theta))
    cfg = pl.PlanConfig(T_low=T_low, T_high=T_high, frost=frost, u_max=u_max)
    return pl.window_study(twin, weather, cfg, base_policy, eval_h=EVAL_H)


if src.startswith("Upload") and upload is None:
    st.info("Upload a CSV in the sidebar, or pick another data source.")
    st.stop()
try:
    df, data_label = get_data(src, folder, team, upload.getvalue() if upload else None)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}")
    st.stop()
twin = get_twin(df)
fc, fc_label = get_fc(site, live)
u_max = float(np.nanpercentile(df["u"], 99.5)) if df["u"].max() > 0 else 50.0
T0 = float(np.clip(df["T_in"].iloc[-1], T_low + 0.5, T_high - 1))
base_policy = "pi" if base_kind.startswith("Well") else "onoff"
cut = scenario.startswith("Gas")
ai, base, avail, sp, cfg = get_runs(tuple(sorted(twin.theta.items())), u_max, T0, fc,
                                    T_low, T_high, frost, cut, base_policy)
m_ai = pl.metrics(ai, cfg, DT, w_unit or None)
m_b = pl.metrics(base, cfg, DT, w_unit or None)
base_name = "PI controller" if base_policy == "pi" else "On/off thermostat"

# ---------------------------------------------------------------- header
st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>Rovion Aql · autonomous greenhouse climate control</h2>",
            unsafe_allow_html=True)
st.caption("Learn how this greenhouse gains and loses heat  →  read the weather forecast  →  "
           "plan the heating ahead of the weather  →  explain it to the grower.  "
           "Prototype. Every simulation is labeled as one.")
t1, t2, t3, t4, t5 = st.tabs(["① Learn", "② Predict", "③ Act", "④ Explain", "Live sensor node"])

# ---------------------------------------------------------------- 1 learn
with t1:
    st.markdown(f"**Data:** {data_label}")
    r = twin.fit_report
    days = len(df) * DT / 86400
    c1, c2, c3 = st.columns(3)
    c1.metric("Readings used", f"{len(df):,}", f"{days:.0f} days at 15 min")
    c2.metric("24 h prediction error, held out days", f"{r['freerun24_rmse_C']:.2f} °C",
              "RMSE, the twin runs blind for a full day", delta_color="off")
    c3.metric("Next step prediction error", f"{r['one_step_rmse_C']:.2f} °C", "RMSE", delta_color="off")
    fig = go.Figure()
    split = r["split_index"]
    val = df.iloc[split:]
    fig.add_trace(go.Scatter(x=val.index, y=val["T_in"], name="Measured inside", line=dict(color=GREY, width=2)))
    for i, (start, sim) in enumerate(r["windows"]):
        idx = df.index[start:start + len(sim)]
        fig.add_trace(go.Scatter(x=idx, y=sim, name="Twin prediction (24 h blind runs)", showlegend=i == 0,
                                 line=dict(color=BLUE, width=2)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=60), yaxis_title="°C",
                      title="Days the AI never saw during learning", legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    st.plotly_chart(fig)
    st.markdown("**What the AI learned about this greenhouse**")
    st.dataframe(pd.DataFrame(twin.describe()), hide_index=True)
    st.caption("Gray box model: physics with learned parameters, fitted by bounded least squares. "
               "Weeks of data are enough, and every number can be checked by a grower or an engineer.")

# ---------------------------------------------------------------- 2 predict
with t2:
    st.markdown(f"**Forecast:** {fc_label} · {site}")
    n_eval = int(EVAL_H * 3600 / DT)
    f = fc.iloc[:n_eval]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=f.index, y=f["I"], name="Sun, W/m²", marker_color="#F5B700", opacity=0.35),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=f.index, y=f["T_out"], name="Outside °C", line=dict(color=NAVY, width=3)))
    tc = f["T_out"].idxmin()
    fig.add_annotation(x=tc, y=f["T_out"].min(), text=f"coldest {f['T_out'].min():.1f} °C",
                       showarrow=True, arrowhead=2)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=60), legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    fig.update_yaxes(title_text="°C", secondary_y=False)
    fig.update_yaxes(title_text="W/m²", secondary_y=True, showgrid=False)
    st.plotly_chart(fig)
    st.caption("The twin turns this forecast into what the next 48 hours will cost, before they happen.")

# ---------------------------------------------------------------- 3 act
with t3:
    pct = 100 * (m_b["heating (unit·h)"] - m_ai["heating (unit·h)"]) / max(1e-9, m_b["heating (unit·h)"])
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Heating vs {base_name}", f"{abs(pct):.1f}% {'less' if pct >= 0 else 'more'}",
              "simulation, this forecast window", delta_color="off")
    c2.metric("Cold stress below crop floor", f"{m_ai['cold stress (°C·h below floor)']:.1f} °C·h",
              f"{base_name}: {m_b['cold stress (°C·h below floor)']:.1f} °C·h", delta_color="off")
    c3.metric("Temperature spread (std)", f"{m_ai['temperature spread (std) °C']:.2f} °C",
              f"{base_name}: {m_b['temperature spread (std) °C']:.2f} °C", delta_color="off")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.62, 0.38])
    x = ai.index
    fig.add_hrect(y0=T_low, y1=T_high, fillcolor=GREEN, opacity=0.07, line_width=0, row=1, col=1)
    fig.add_hline(y=frost, line=dict(color=RED, dash="dot"), row=1, col=1,
                  annotation_text="frost floor (locked)", annotation_position="bottom left")
    if avail is not None:
        cut_idx = x[np.asarray(avail)[:len(x)] < 0.5]
        if len(cut_idx):
            for row in (1, 2):
                fig.add_vrect(x0=cut_idx[0], x1=cut_idx[-1] + pd.Timedelta(seconds=DT), fillcolor=RED,
                              opacity=0.08, line_width=0, row=row, col=1)
    fig.add_trace(go.Scatter(x=x, y=base["T_in"], name=base_name, line=dict(color=GREY, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=ai["T_in"], name="Rovion Aql (AI)", line=dict(color=BLUE, width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=base["u"], name=f"{base_name} heating", line=dict(color=GREY, width=1.5),
                             showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=ai["u"], name="AI heating", line=dict(color=BLUE, width=2),
                             fill="tozeroy", fillcolor="rgba(10,79,240,0.12)", showlegend=False), 2, 1)
    fig.update_yaxes(title_text="inside °C", row=1, col=1)
    fig.update_yaxes(title_text="heating", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=60), legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    st.plotly_chart(fig)
    table = pd.DataFrame({"Rovion Aql (AI)": m_ai, base_name: m_b}).round(2)
    st.dataframe(table)
    st.caption(f"SIMULATION, {EVAL_H} h, re-planned every hour. The simulated greenhouse is deliberately "
               "different from the AI's model (15% more heat loss, a 10% weaker heater, 20% less sun), so the AI "
               "plans with an imperfect model, as in a real greenhouse. Both controllers face the same weather, "
               f"which differs from the forecast. The baseline set point ({sp:.1f} °C) was tuned so its coldest "
               "moment matches the AI's: same safety margin. One forecast window, not a measured field result.")

    if src.startswith("Real"):
        with st.expander("Many winter windows: the fair check across real weather", expanded=False):
            st.markdown("One forecast window can be lucky. This repeats the same fair comparison over every "
                        "5th day of the dataset's real winter weather (Dec 2019 to Feb 2020, Bleiswijk NL), "
                        f"against the **{base_name}**.")
            if st.button("Run the winter check (a few seconds)"):
                st.session_state["study"] = (base_policy, get_study(folder, tuple(sorted(twin.theta.items())),
                                                                    u_max, T_low, T_high, frost, base_policy))
            if st.session_state.get("study", (None,))[0] == base_policy:
                res = st.session_state["study"][1]
                if len(res):
                    col = "AI heat vs baseline %"
                    med = float(res[col].median())
                    s1, s2, s3 = st.columns(3)
                    s1.metric(f"Heat vs {base_name}, median", f"{abs(med):.1f}% {'less' if med <= 0 else 'more'}",
                              f"range {res[col].min():+.1f}% to {res[col].max():+.1f}% · {len(res)} windows",
                              delta_color="off")
                    s2.metric("Temperature spread, median", f"{res['spread °C, AI'].median():.2f} °C",
                              f"{base_name}: {res['spread °C, baseline'].median():.2f} °C", delta_color="off")
                    s3.metric("Cold stress, total", f"{res['cold stress °C·h, AI'].sum():.1f} °C·h",
                              f"{base_name}: {res['cold stress °C·h, baseline'].sum():.1f} °C·h", delta_color="off")
                    st.dataframe(res, hide_index=True)
                    st.caption("SIMULATION on real weather, with the same imperfect greenhouse and equal safety "
                               "margin as above. Negative heat % means the AI used less. Not a measured field "
                               "result.")

# ---------------------------------------------------------------- 4 explain
with t4:
    facts = ex.build_facts(site, fc, ai, base, m_ai, m_b, cfg, "supply cut" if cut else "normal", avail)
    cols = st.columns(3)
    msgs = {}
    for col, (lang, title) in zip(cols, [("en", "English"), ("uz", "O'zbekcha"), ("ru", "Русский")]):
        msg, how, detail = ex.compose(facts, lang, use_llm)
        msgs[lang] = msg
        with col:
            st.markdown(f"**{title}**")
            st.info(msg)
            st.caption(f"Written by: {how}")
            if detail:
                with st.expander("Rejected LLM message"):
                    st.write(detail)
    st.markdown("**Number guard:** every number in a message must come from the controller's own facts. "
                "If the language model invents or changes one, its message is thrown away.")
    if st.button("Check Telegram connection"):
        st.write(ex.telegram_check())
    with st.expander("Facts the message is allowed to use"):
        st.json(ex.public_facts(facts))
    b1, b2, b3 = st.columns(3)
    for b, lang, name in ((b1, "en", "English"), (b2, "uz", "Uzbek"), (b3, "ru", "Russian")):
        if b.button(f"Send {name} to Telegram"):
            st.write(ex.send_telegram(msgs[lang]))

# ---------------------------------------------------------------- live node
with t5:
    st.markdown("**Rovion sentinel-node**: STM32F411 with an SHT3x sensor, register level drivers written "
                "from the datasheets. In a pilot, these readings feed the twin.")
    port = st.text_input("Serial port", value=os.getenv("AQL_SERIAL", "/dev/tty.usbmodem1103"))
    secs = st.slider("Read for (seconds)", 3, 30, 10)
    if st.button("Read live readings"):
        try:
            live_df = sensor.read_serial(port, 115200, secs)
            if live_df.empty:
                st.warning("No readings parsed. Check the port and that the node prints numbers.")
            else:
                last = live_df.iloc[-1]
                c1, c2 = st.columns(2)
                c1.metric("Air temperature", f"{last.temp_C:.2f} °C")
                if pd.notna(last.rh_pct):
                    c2.metric("Relative humidity", f"{last.rh_pct:.1f} %")
                st.line_chart(live_df.set_index("time")["temp_C"])
                st.dataframe(live_df.tail(10), hide_index=True)
        except Exception as e:  # noqa: BLE001
            st.error(f"{type(e).__name__}: {e}")

st.divider()
st.caption("Savings figures for predictive climate control in published research describe the technology "
           "class. Rovion's own baselines begin with its first pilot site.")
