"""Excitation signals for actuator identification.

Every generator returns the position *offset* (rad) around the operating point
sampled at ``t`` (s). Amplitudes are in rad. Signals start and end at zero
offset with smooth fade-in / fade-out so the servo is not kicked.
"""
from __future__ import annotations

import numpy as np


def _fade(t: np.ndarray, duration: float, ramp: float) -> np.ndarray:
    if ramp <= 0:
        return np.ones_like(t)
    w = np.ones_like(t)
    a = t < ramp
    b = t > duration - ramp
    w[a] = 0.5 - 0.5 * np.cos(np.pi * t[a] / ramp)
    w[b] = 0.5 - 0.5 * np.cos(np.pi * (duration - t[b]) / ramp)
    return np.clip(w, 0.0, 1.0)


def step(t, amplitude: float, t_step: float = 0.5, **_):
    """Single step at ``t_step`` (dead time, rise time, overshoot)."""
    return np.where(t >= t_step, amplitude, 0.0)


def staircase(t, amplitude: float, levels: int = 4, hold: float = 0.8, **_):
    """Up and down steps of increasing size: shows saturation and friction (dead band)."""
    seq = [amplitude * k / levels for k in range(1, levels + 1)]
    seq = [0.0] + [v for s in seq for v in (s, -s)] + [0.0]
    idx = np.minimum((t // hold).astype(int), len(seq) - 1)
    return np.asarray(seq)[idx]


def chirp(t, amplitude: float, f0: float = 0.2, f1: float = 10.0, duration: float | None = None,
          ramp: float = 0.5, **_):
    """Linear frequency sweep f0 -> f1 (Hz). The workhorse for Bode plots."""
    T = float(duration if duration is not None else t[-1])
    k = (f1 - f0) / T
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return amplitude * np.sin(phase) * _fade(t, T, ramp)


def log_chirp(t, amplitude: float, f0: float = 0.2, f1: float = 10.0, duration: float | None = None,
              ramp: float = 0.5, **_):
    """Exponential sweep: same time per octave, better low-frequency resolution."""
    T = float(duration if duration is not None else t[-1])
    r = np.log(f1 / f0)
    phase = 2 * np.pi * f0 * T / r * (np.exp(r * t / T) - 1)
    return amplitude * np.sin(phase) * _fade(t, T, ramp)


def constant_velocity_chirp(t, velocity: float, f0: float = 0.2, f1: float = 10.0,
                            duration: float | None = None, ramp: float = 0.5, amplitude: float | None = None, **_):
    """Chirp whose amplitude shrinks with frequency so the peak velocity stays at
    ``velocity`` (rad/s): high frequencies without hitting the servo's speed limit."""
    T = float(duration if duration is not None else t[-1])
    k = (f1 - f0) / T
    f = f0 + k * t
    amp = velocity / (2 * np.pi * f)
    if amplitude is not None:
        amp = np.minimum(amp, amplitude)
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return amp * np.sin(phase) * _fade(t, T, ramp)


def multisine(t, amplitude: float, f0: float = 0.2, f1: float = 10.0, n: int = 20, duration: float | None = None,
              ramp: float = 0.5, seed: int = 0, **_):
    """Sum of ``n`` log-spaced sines with Schroeder phases (low crest factor),
    scaled so the peak is ``amplitude``. Excites all frequencies at once."""
    T = float(duration if duration is not None else t[-1])
    freqs = np.geomspace(f0, f1, n)
    k = np.arange(1, n + 1)
    phases = -np.pi * k * (k - 1) / n
    y = np.sum(np.sin(2 * np.pi * freqs[:, None] * t[None, :] + phases[:, None]), axis=0)
    y = y / max(np.abs(y).max(), 1e-9) * amplitude
    return y * _fade(t, T, ramp)


def prbs(t, amplitude: float, dt_switch: float = 0.05, duration: float | None = None, ramp: float = 0.3,
         seed: int = 0, **_):
    """Pseudo-random binary sequence (+-amplitude, switching on a ``dt_switch``
    grid, 50 % chance). Broad-band, good for fitting delays and friction."""
    T = float(duration if duration is not None else t[-1])
    rng = np.random.default_rng(seed)
    n = int(np.ceil(T / dt_switch)) + 1
    seq = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    idx = np.minimum((t // dt_switch).astype(int), n - 1)
    return amplitude * seq[idx] * _fade(t, T, ramp)


def sine(t, amplitude: float, f0: float = 1.0, duration: float | None = None, ramp: float = 0.5, **_):
    """Single-frequency dwell at ``f0`` (Hz)."""
    T = float(duration if duration is not None else t[-1])
    return amplitude * np.sin(2 * np.pi * f0 * t) * _fade(t, T, ramp)


SIGNALS = {
    "step": step,
    "staircase": staircase,
    "chirp": chirp,
    "log_chirp": log_chirp,
    "cv_chirp": constant_velocity_chirp,
    "multisine": multisine,
    "prbs": prbs,
    "sine": sine,
}


def generate(name: str, duration: float, rate: float, **params) -> tuple[np.ndarray, np.ndarray]:
    """Sample signal ``name`` -> (t, offset)."""
    if name not in SIGNALS:
        raise KeyError(f"unknown signal {name!r}, choose from {sorted(SIGNALS)}")
    t = np.arange(0.0, duration, 1.0 / rate)
    return t, SIGNALS[name](t, duration=duration, **params)
