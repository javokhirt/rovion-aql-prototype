"""Read live readings from a Rovion sentinel-node (STM32 + SHT3x) over USB serial.

The node prints one reading per line. Any line with numbers works: the first
number is taken as temperature (°C), the second, if present, as humidity (%RH).
Examples that parse:  "T=21.43 RH=38.2"   "21.43,38.2"   "temp_c: 21.43"
"""
from __future__ import annotations

import re
import time

import pandas as pd

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_line(line: str):
    nums = [float(x) for x in NUM.findall(line)]
    if not nums:
        return None
    t = nums[0]
    if not -40.0 <= t <= 85.0:          # SHT3x range; skip counters and junk
        return None
    rh = nums[1] if len(nums) > 1 and 0.0 <= nums[1] <= 100.0 else None
    return t, rh


def read_serial(port: str, baud: int = 115200, seconds: float = 10.0) -> pd.DataFrame:
    try:
        import serial  # pyserial
    except ImportError as e:
        raise RuntimeError("pip install pyserial") from e
    rows = []
    with serial.Serial(port, baud, timeout=1) as s:
        end = time.time() + seconds
        while time.time() < end:
            raw = s.readline().decode("utf-8", errors="ignore").strip()
            p = parse_line(raw)
            if p:
                rows.append((pd.Timestamp.now(), p[0], p[1], raw))
    return pd.DataFrame(rows, columns=["time", "temp_C", "rh_pct", "raw"])
