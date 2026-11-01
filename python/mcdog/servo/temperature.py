"""Present_Temperature of the STS3215 has glitches: single readings or bursts of up to 3
of up to 150 degC while the servo is at ~30 degC (seen on every joint of the RH leg).
A running median over a few samples removes them; the temperature itself changes slowly."""
from __future__ import annotations

from collections import deque

import numpy as np

TEMPERATURE_WINDOW = 9  # samples


def median_filter(x: np.ndarray, n: int = TEMPERATURE_WINDOW) -> np.ndarray:
    """Running median over ``n`` samples (centred, shorter at the ends), for recorded data."""
    x = np.asarray(x, dtype=float)
    h = n // 2
    return np.array([np.median(x[max(0, i - h): i + h + 1]) for i in range(len(x))])


class TemperatureFilter:
    """Running median of the last ``n`` readings per joint, for live data.
    Until ``n`` readings are in, the median of the readings so far."""

    def __init__(self, n: int = TEMPERATURE_WINDOW):
        self.n = n
        self._buf: deque[np.ndarray] = deque(maxlen=n)

    def update(self, temperature: np.ndarray) -> np.ndarray:
        t = np.asarray(temperature, dtype=float)
        if self._buf and self._buf[-1].shape != t.shape:  # other joints than before
            self._buf.clear()
        self._buf.append(t)
        return np.median(np.stack(self._buf), axis=0)

    @property
    def full(self) -> bool:
        return len(self._buf) == self.n
