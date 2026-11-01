"""Supply voltage of the servo bus (3S LiPo or a bench supply): state of charge estimate
and rate-limited low-voltage warnings. The servos measure their own supply (0.1 V)."""
from __future__ import annotations

import sys
import time
from collections import deque

import numpy as np

# 3S LiPo at rest, V -> %: typical curve, not measured on our pack. Under load it reads lower.
_LIPO_3S = ((9.6, 0), (10.5, 5), (11.1, 15), (11.4, 30), (11.6, 45), (11.8, 55), (12.0, 70),
            (12.3, 85), (12.6, 100))


def lipo_percent(volts: float) -> float:
    v, p = zip(*_LIPO_3S)
    return float(np.interp(volts, v, p))


def describe(volts: float) -> str:
    return f"{volts:.1f} V (3S LiPo at rest ~{lipo_percent(volts):.0f} %)"


class SupplyMonitor:
    """Median of recent bus voltages; ``update`` prints a warning (at most every
    ``every`` s) below ``warn`` (battery low) and below ``stop`` (stop now)."""

    def __init__(self, warn: float, stop: float, every: float = 10.0, out=sys.stderr):
        self.warn, self.stop, self.every, self.out = warn, stop, every, out
        self._v: deque[float] = deque(maxlen=9)
        self._last = -1e9

    def update(self, voltages) -> float:
        v = np.asarray(voltages, dtype=float)
        if v.size:
            self._v.append(float(np.min(v)))  # the servo with the lowest supply (end of a cable)
        volts = float(np.median(self._v)) if self._v else float("nan")
        if len(self._v) >= 3 and volts < self.warn and time.monotonic() - self._last > self.every:
            self._last = time.monotonic()
            level = "STOP and charge the battery" if volts < self.stop else "battery low, charge soon"
            print(f"WARNING supply {describe(volts)}: {level}", file=self.out)
        return volts
