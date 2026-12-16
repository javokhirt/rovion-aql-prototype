# Rovion Aql: autonomous AI climate control for greenhouses

Rovion Aql learns how a greenhouse gains and loses heat, reads the weather forecast, plans the heating 24 hours ahead, and explains the plan to the grower in Uzbek, Russian or English over Telegram.

This is the prototype for the **Nittany AI Challenge 2026 to 27** (prototype phase), built by [Rovion Controls](https://rovioncontrols.com). Every simulated result in the app and in this README is labeled as a simulation.

![Learn, Predict, Act, Explain](docs/screenshot.png)
<!-- Add a screenshot of the app at docs/screenshot.png, or delete the line above. -->

## What it does

| Step | What happens | Code |
|---|---|---|
| **Learn** | Fits a physics model (a "thermal twin") to real sensor history. The equation shape is fixed physics; the AI learns the greenhouse's own constants: heat loss, heater gain, solar gain, vent, screen and lamp effects. Fitted by bounded least squares (SciPy), then tested on 24 hour blind runs over days it never saw. | `aql/twin.py` |
| **Predict** | Pulls a live hourly forecast (outside temperature, solar radiation) from Open-Meteo and runs the twin forward. Falls back to a labeled sample forecast when offline. | `aql/weather.py` |
| **Act** | Model predictive control: a linear program (HiGHS) plans 24 hours of heating, then re-plans every hour from the newest measurement. A running model-error correction (like an integral term) absorbs the gap between the model and the real greenhouse. A crop floor with a 0.5 °C margin, heater limits and an energy screen schedule are built in. | `aql/planner.py` |
| **Safety cage** | A deterministic frost floor sits *outside* the optimizer. Near it, the heater goes to full no matter what the plan says. The AI cannot lower it or touch combustion safety. | `aql/planner.py` |
| **Explain** | Turns the controller's facts into a short message in Uzbek (Latin script), Russian or English, from a template or an optional LLM. A number guard rejects any message containing a number the controller did not produce, and any Uzbek message containing Cyrillic, and falls back to the template. | `aql/explain.py` |
| **Live sensor node** | Reads Rovion's own STM32 + SHT3x sensor node over USB serial (register level drivers written from the datasheets, in the separate `sentinel-node` firmware repo). In this prototype the readings are displayed only; in a pilot they feed the twin. | `aql/sensor.py` |

## Results

### Real data: how well the twin learns a greenhouse

Dataset: Autonomous Greenhouse Challenge, Second Edition (2019), Wageningen University & Research, **Reference compartment** (run by expert Dutch growers). 15,857 readings over 165 days at 15 minute steps.

| Test | Error (RMSE) |
|---|---|
| Next 15 minute step | 0.47 °C |
| 24 hours free running, on days the model never saw | 2.54 °C |

The 24 hour number is the honest one: the model predicts a full day ahead with nothing correcting it. The one air node model is the main limit (see below).

### Simulation: the AI planner against standard control

**SIMULATION. Not a field result.** 14 real winter weather windows (Dec 2019 to Feb 2020), 48 hours each, from the same dataset. Reproduce it in the app: **Act tab > Many winter windows > Run**.

| Compared with | Heat used by the AI | Temperature spread (std) | Cold stress (°C·h below the crop floor, all windows) |
|---|---|---|---|
| Well tuned PI controller | About equal: median 1.0% more (range 6.1% less to 5.9% more) | 0.17 °C vs 0.27 °C | 1.8 vs 6.7 |
| On/off thermostat | Less in all 14 windows: median 12.3% less (range 7.7% to 18.8% less) | 0.17 °C vs 0.40 °C | 1.8 vs 1.3 |

How the test is kept fair:

1. **The simulated greenhouse is not the AI's model.** It loses 15% more heat, its heater is 10% weaker and it gets 20% less sun than the AI expects. Every difference works against the AI.
2. **Equal safety margin.** The baseline's set point is tuned so its coldest moment matches the AI's coldest moment. Neither controller saves energy by simply running colder.
3. **Forecast error.** The AI plans on the forecast; the greenhouse experiences the forecast plus random error (1 °C std).

What this says: against a well tuned automatic controller there is little energy left to save, and the AI's gain is a steadier climate with less time in the cold. Against simple on/off control, which is closer to what many existing greenhouses run, it uses less heat. Rovion's own measured savings start with the first pilot greenhouse.

## Run it

Python 3.11 or newer, Mac or Linux.

```bash
git clone https://github.com/javokhirt/rovion-aql-prototype.git
cd rovion-aql-prototype
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

It opens in the browser. With no dataset and no internet it still runs on a synthetic greenhouse and a sample forecast, both labeled in the app.

Run the tests:

```bash
pytest -q
```

Six tests: twin accuracy on unseen days, plan limits, supply cut ride through, the safety cage, the fair comparison (imperfect model, equal margin), and the number guard with the Uzbek script check.

### Use the real greenhouse data

The dataset is not in this repo. Download it (license CC0):

> Hemming, S., de Zwart, F., Elings, A., Petropoulou, A., Righini, I. (2020). *Autonomous Greenhouse Challenge, Second Edition (2019).* 4TU.ResearchData. https://doi.org/10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7

In the app sidebar choose **Real greenhouse data (AGC 2019, CC0)** and paste the path to the `.7z` file (the app extracts it with `py7zr`) or to an extracted folder. Pick the **Reference** compartment. You can also set `AGC_DIR` to that path.

The loader reads `GreenhouseClimate.csv` (`Tair`, `PipeLow`, `PipeGrow`, `VentLee`, `Ventwind`, `EnScr`, `AssimLight`) and `Weather.csv` (`Tout`, `Iglob`). Any other greenhouse works through **Upload CSV** with columns `time, T_in, T_out, u, I` (plus `vent`, `screen`, `lamp` if available).

### Optional: LLM and Telegram

Copy the example settings file, fill in what you use, and restart the app:

```bash
cp .env.example .env
```

* **LLM phrasing.** Set `ANTHROPIC_API_KEY` (default model `claude-haiku-5-5`), or `AQL_LLM_BASE_URL`, `AQL_LLM_API_KEY` and `AQL_LLM_MODEL` for any OpenAI compatible API. The LLM only rephrases the controller's facts; the number guard checks its output.
* **Telegram.** Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. Step by step instructions are in `.env.example`. The Explain tab has a **Check Telegram connection** button.

The sidebar shows whether a key was found. `.env` is in `.gitignore` and never committed.

**Sensor node.** Plug the node in, find the port (`ls /dev/tty.usb*` on Mac), and enter it in the Live sensor node tab or set `AQL_SERIAL`. The node prints one reading per line at 115200 baud, for example `T=21.43 RH=38.2`: the first number is °C, the second is %RH.

## Limits

* **One air node.** A real greenhouse also stores heat in soil, structure and crop, which is the main source of the 2.54 °C day ahead error. A two node model is the next step.
* **Heating only.** Humidity, CO2 and crop growth are not modeled yet. Vents and screens follow simple rules; the AI plans the heater.
* **Simulated comparison.** The results above come from a simulated greenhouse driven by real weather, not from a controlled greenhouse. Savings depend heavily on the baseline.
* **No closed loop on hardware yet.** The sensor node's readings are displayed, not yet fed to the twin.

## Repository layout

```
app.py              Streamlit dashboard: Learn, Predict, Act, Explain, Live sensor node
aql/twin.py         thermal twin and its fit
aql/planner.py      MPC, PI and on/off baselines, safety cage, metrics, winter window study
aql/weather.py      Open-Meteo forecast and offline sample
aql/data.py         synthetic greenhouse, AGC 2019 loader, CSV loader
aql/explain.py      facts, messages, LLM call, number guard, Telegram
aql/sensor.py       serial reader for the sensor node
tests/test_core.py  tests
```

## About

Built by Javohir Tuychiyev (Computer Science, Penn State Harrisburg), founder of Rovion Controls.
Contact: hello@rovioncontrols.com · [rovioncontrols.com](https://rovioncontrols.com)

Code © 2026 Rovion Controls. All rights reserved.
Dataset © Wageningen University & Research, CC0.
