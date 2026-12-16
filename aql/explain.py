"""Explain the plan to the grower in plain words, in Uzbek or English.

Two modes:
  * template: always works, offline, numbers inserted directly
  * LLM: rewrites the same facts more naturally (needs an API key)

The NUMBER GUARD: every number in the LLM's message must already be in the
facts the controller produced. If the model invents or changes a number, the
message is rejected and the template is sent instead. The language model
explains; it never decides and never makes up data.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
_SECRET_KEYS = ("ANTHROPIC_API_KEY", "AQL_LLM_BASE_URL", "AQL_LLM_API_KEY", "AQL_LLM_MODEL",
                "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")


def load_local_env() -> None:
    """Pull keys from .env or .streamlit/secrets.toml. A variable already set in the shell wins."""
    try:
        from dotenv import load_dotenv
        load_dotenv(_ROOT / ".env", override=False)
    except ImportError:
        pass
    secrets = _ROOT / ".streamlit" / "secrets.toml"
    if not secrets.is_file():
        return
    try:
        import tomllib
        data = tomllib.loads(secrets.read_text())
    except Exception:
        return
    for key in _SECRET_KEYS:
        val = data.get(key)
        if val and not os.getenv(key):
            os.environ[key] = str(val)


load_local_env()

CYRILLIC = re.compile("[\u0400-\u04FF]")   # any Cyrillic letter
UZ_NAMES = {"Tashkent": "Toshkent", "Fergana": "Farg'ona", "Harrisburg": "Harrisburg",
            "Bleiswijk": "Bleiswijk"}
PRIVATE = ("heating_change_pct", "cold_stress_ai_Ch", "cold_stress_baseline_Ch")


def public_facts(f: dict) -> dict:
    """The facts a message may quote (no comparisons against a hypothetical baseline)."""
    return {k: v for k, v in f.items() if v is not None and k not in PRIVATE}


RU_GEN = {"Tashkent": "Ташкента", "Fergana": "Ферганы", "Harrisburg": "Гаррисберга", "Bleiswijk": "Блейсвейка"}
RU_DAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
EN_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
UZ_DAYS = ["dushanba", "seshanba", "chorshanba", "payshanba", "juma", "shanba", "yakshanba"]


def _when(ts) -> dict:
    return {"en": f"{EN_DAYS[ts.weekday()]} {ts:%H:%M}", "uz": f"{UZ_DAYS[ts.weekday()]} soat {ts:%H:%M}",
            "ru": f"{RU_DAYS[ts.weekday()]} {ts:%H:%M}"}


def _fmt(x, nd=1):
    return f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def build_facts(site, fc, ai_log, base_log, m_ai, m_base, cfg, scenario, avail=None):
    """Facts the message may use. Rounded once, here, so the guard can check them."""
    n = len(ai_log)
    T_out = fc["T_out"].iloc[:n]
    t_cold = T_out.idxmin()
    facts = {
        "site": site.split(",")[0],
        "horizon_hours": int(round(n * (fc.index[1] - fc.index[0]).total_seconds() / 3600)),
        "coldest_outside_C": round(float(T_out.min()), 1),
        "coldest_time": t_cold.strftime("%H:%M"),
        "coldest_when": _when(t_cold),
        "crop_floor_C": round(float(cfg.T_low), 1),
        "crop_ceiling_C": round(float(cfg.T_high), 1),
        "frost_floor_C": round(float(cfg.frost), 1),
        "scenario": scenario,
    }
    # when does the AI start heating ahead of the coldest point?
    u = ai_log["u"].to_numpy()
    i_cold = int(np.argmin(np.abs((ai_log.index - t_cold).total_seconds())))
    on = u > 0.05 * cfg.u_max
    start = None
    if on[:i_cold + 1].any():
        j = i_cold
        while j > 0 and on[j - 1]:
            j -= 1
        if on[j]:
            start = ai_log.index[j]
    facts["heating_start_time"] = start.strftime("%H:%M") if start is not None else None
    facts["heating_start_when"] = _when(start) if start is not None else None
    e_ai, e_b = m_ai["heating (unit·h)"], m_base["heating (unit·h)"]
    facts["heating_change_pct"] = round(100.0 * (e_b - e_ai) / e_b, 1) if e_b > 0 else 0.0
    facts["cold_stress_ai_Ch"] = round(m_ai["cold stress (°C·h below floor)"], 1)
    facts["cold_stress_baseline_Ch"] = round(m_base["cold stress (°C·h below floor)"], 1)
    if avail is not None and (np.asarray(avail)[:n] < 0.5).any():
        cut = ai_log.index[np.asarray(avail)[:n] < 0.5]
        facts["supply_cut_start"] = cut[0].strftime("%H:%M")
        facts["supply_cut_end"] = (cut[-1] + (fc.index[1] - fc.index[0])).strftime("%H:%M")
        facts["supply_cut_when"] = _when(cut[0])
        before = ai_log.loc[ai_log.index < cut[0], "T_in"]
        facts["warmest_before_cut_C"] = round(float(before.iloc[-8:].max()), 1) if len(before) else None
    return facts


def template_message(f: dict, lang: str = "en") -> str:
    cut = "supply_cut_start" in f
    if lang == "ru":
        site = RU_GEN.get(f["site"], f["site"])
        s = (f"Rovion Aql: план для {site} на {f['horizon_hours']} ч. "
             f"Самая холодная точка: {_fmt(f['coldest_outside_C'])} °C снаружи, {f['coldest_when']['ru']}. ")
        if cut:
            s += (f"Ожидается отключение газа: {f['supply_cut_when']['ru']}, до {f['supply_cut_end']}. "
                  f"Поэтому я заранее прогрею теплицу. ")
        elif f.get("heating_start_when"):
            s += f"Начну плавный нагрев: {f['heating_start_when']['ru']}. "
        s += (f"Температура культуры не опустится ниже {_fmt(f['crop_floor_C'])} °C. "
              f"Порог защиты от заморозков {_fmt(f['frost_floor_C'])} °C заблокирован: "
              f"ИИ не может его изменить. (Симуляция)")
        return s
    if lang == "uz":
        site = UZ_NAMES.get(f["site"], f["site"])
        s = (f"Rovion Aql: {site} uchun keyingi {f['horizon_hours']} soatlik reja. "
             f"Eng sovuq payt: {f['coldest_when']['uz']} atrofida, tashqarida {_fmt(f['coldest_outside_C'])} °C. ")
        if cut:
            s += (f"{f['supply_cut_when']['uz'].capitalize()} dan {f['supply_cut_end']} gacha gaz ta'minotida uzilish kutilmoqda, "
                  f"shuning uchun issiqxonani oldindan isitaman. ")
        elif f.get("heating_start_time"):
            s += f"Isitishni {f['heating_start_when']['uz']} da asta boshlayman. "
        s += (f"Ekin haroratini {_fmt(f['crop_floor_C'])} °C dan yuqori ushlab turaman. "
              f"Sovuqdan himoya chegarasi {_fmt(f['frost_floor_C'])} °C qulflangan: "
              f"sun'iy intellekt uni o'zgartira olmaydi. (Simulyatsiya)")
        return s
    s = (f"Rovion Aql plan for {f['site']}, next {f['horizon_hours']} hours. "
         f"Coldest point: {_fmt(f['coldest_outside_C'])} °C outside around {f['coldest_when']['en']}. ")
    if cut:
        s += (f"A gas supply cut is expected from {f['supply_cut_when']['en']} to {f['supply_cut_end']}, "
              f"so I will warm the greenhouse ahead of it. ")
    elif f.get("heating_start_time"):
        s += f"I will start gentle heating at {f['heating_start_when']['en']}. "
    s += (f"The crop stays above {_fmt(f['crop_floor_C'])} °C. "
          f"The frost floor of {_fmt(f['frost_floor_C'])} °C is locked: the AI cannot change it. (Simulation)")
    return s


# ---------------------------------------------------------------------------
NUM = re.compile(r"(?<![\w])-?\d+(?:[.,]\d+)?")


def allowed_numbers(f: dict) -> set:
    out = set()
    vals = []
    for v in f.values():
        vals.extend(v.values() if isinstance(v, dict) else [v])
    for v in vals:
        if isinstance(v, (int, float)) and v is not None:
            out.add(round(float(v), 1))
            out.add(round(abs(float(v)), 1))
        elif isinstance(v, str):
            for tok in NUM.findall(v.replace(":", " ")):
                out.add(round(float(tok.replace(",", ".")), 1))
    return out


def number_guard(text: str, f: dict):
    ok_set = allowed_numbers(f)
    bad = []
    for tok in NUM.findall(text.replace(":", " ")):
        val = round(float(tok.replace(",", ".")), 1)
        if val not in ok_set and abs(val) not in ok_set:
            bad.append(tok)
    return len(bad) == 0, bad


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or (os.getenv("AQL_LLM_BASE_URL") and os.getenv("AQL_LLM_API_KEY")))


def llm_message(f: dict, lang: str = "en", timeout: float = 25.0) -> str | None:
    """Anthropic if ANTHROPIC_API_KEY is set; otherwise any OpenAI compatible
    endpoint via AQL_LLM_BASE_URL + AQL_LLM_API_KEY + AQL_LLM_MODEL."""
    language = {"uz": "Uzbek, Latin script only", "ru": "Russian"}.get(lang, "English")
    end_word = {"uz": "(Simulyatsiya)", "ru": "(Симуляция)"}.get(lang, "(Simulation)")
    system = ("You write a short Telegram message from a greenhouse climate controller to the grower. "
              "Use ONLY numbers and times that appear in FACTS, written exactly as given. "
              "Do not add any other number, date, price, percentage or claim. "
              f"Language: {language}. At most 60 words. Plain text, no emoji. End with {end_word}.")
    user = "FACTS: " + json.dumps(public_facts(f), ensure_ascii=False)
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"},
                          json={"model": os.getenv("AQL_LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 300,
                                "system": system, "messages": [{"role": "user", "content": user}]},
                          timeout=timeout)
        r.raise_for_status()
        return "".join(p.get("text", "") for p in r.json().get("content", [])).strip() or None
    base, okey = os.getenv("AQL_LLM_BASE_URL"), os.getenv("AQL_LLM_API_KEY")
    if base and okey:
        r = requests.post(base.rstrip("/") + "/chat/completions",
                          headers={"Authorization": f"Bearer {okey}", "content-type": "application/json"},
                          json={"model": os.getenv("AQL_LLM_MODEL", ""), "max_tokens": 300,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]},
                          timeout=timeout)
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip() or None
    return None


def compose(f: dict, lang: str = "en", use_llm: bool = False):
    """Returns (message, how, guard_detail)."""
    tmpl = template_message(f, lang)
    if use_llm:
        try:
            msg = llm_message(f, lang)
        except Exception as e:  # noqa: BLE001
            return tmpl, f"template (LLM error: {type(e).__name__})", None
        if msg:
            ok, bad = number_guard(msg, public_facts(f))
            if lang == "uz" and CYRILLIC.search(msg):
                ok, bad = False, bad + ["Cyrillic letters"]
            if ok:
                return msg, "LLM, passed the number guard", None
            return tmpl, "template (LLM message rejected by the number guard)", {"rejected": msg, "bad": bad}
        if not llm_available():
            return tmpl, "template (no API key in .env)", None
        return tmpl, "template (LLM returned an empty message)", None
    return tmpl, "template", None


def telegram_ready() -> bool:
    return bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))


def telegram_check() -> str:
    """Confirm the bot token with Telegram, then confirm the chat id, without sending a message."""
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token:
        return "No bot token yet. Add TELEGRAM_BOT_TOKEN to the .env file and restart the app."
    try:
        me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15)
    except requests.RequestException as e:
        return f"Could not reach Telegram ({type(e).__name__})."
    if not me.ok:
        return "Telegram rejected the bot token. In Telegram, open @BotFather and copy the token again."
    username = me.json().get("result", {}).get("username", "bot")
    if not chat_id:
        return (f"Bot @{username} is valid. Chat id is still missing. Open your bot, press Start, "
                "send it any message, then put TELEGRAM_CHAT_ID in .env.")
    try:
        chat = requests.get(f"https://api.telegram.org/bot{token}/getChat",
                            params={"chat_id": chat_id}, timeout=15)
    except requests.RequestException as e:
        return f"Bot @{username} is valid, but the chat check failed ({type(e).__name__})."
    if chat.ok:
        info = chat.json().get("result", {})
        who = info.get("first_name") or info.get("title") or info.get("username") or "your chat"
        return f"Connected. Bot @{username} can message {who}."
    return (f"Bot @{username} is valid, but that chat id was not found. Open the bot, press Start, "
            "send any message, then try again.")


def send_telegram(text: str, token: str | None = None, chat_id: str | None = None) -> str:
    token = token or os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return "Telegram not configured. Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to the .env file, then restart the app."
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": text}, timeout=15)
    return "Sent to Telegram." if r.ok else f"Telegram error {r.status_code}: {r.text[:200]}"
