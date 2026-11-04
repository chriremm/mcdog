"""Health of the computer the web app runs on (the Pi on the robot): CPU temperature, load,
throttling / undervoltage, Wi-Fi signal, uptime. Every value is optional (None if unknown),
so this also works on a laptop. Cached, the status goes out at 5 Hz."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

# vcgencmd get_throttled bits (Raspberry Pi): now / since boot
_THROTTLE = {0: "undervoltage", 1: "arm frequency capped", 2: "throttled", 3: "soft temperature limit"}


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cpu_temp() -> float | None:
    v = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(v) / 1000.0, 1) if v and v.lstrip("-").isdigit() else None


def _throttled() -> dict | None:
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1).stdout
        bits = int(out.strip().split("=")[1], 16)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return {"now": [n for b, n in _THROTTLE.items() if bits >> b & 1],
            "since_boot": [n for b, n in _THROTTLE.items() if bits >> (b + 16) & 1]}


def _wifi_dbm() -> float | None:
    v = _read("/proc/net/wireless")
    for line in (v or "").splitlines()[2:]:
        parts = line.split()
        if len(parts) > 3:
            try:
                return float(parts[3].rstrip("."))
            except ValueError:
                pass
    return None


def _uptime() -> float | None:
    v = _read("/proc/uptime")
    return float(v.split()[0]) if v else None


class SystemInfo:
    def __init__(self, every: float = 2.0):
        self.every = every
        self._t = -1e9
        self._cache: dict = {}

    def get(self) -> dict:
        if time.monotonic() - self._t > self.every:
            self._t = time.monotonic()
            load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
            self._cache = {"cpu_temp": _cpu_temp(), "load": round(load, 2) if load is not None else None,
                           "cpus": os.cpu_count(), "throttled": _throttled(), "wifi_dbm": _wifi_dbm(),
                           "uptime": _uptime()}
        return self._cache
