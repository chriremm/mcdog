"""Frequency response, step metrics and model fitting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ServoModel
from .recording import Recording


# ----------------------------------------------------------------------------- frequency response
@dataclass
class FrequencyResponse:
    freq: np.ndarray       # Hz
    gain: np.ndarray       # |Q/Q_cmd|
    phase: np.ndarray      # deg (unwrapped)
    coherence: np.ndarray  # 0..1

    @property
    def gain_db(self) -> np.ndarray:
        return 20 * np.log10(np.maximum(self.gain, 1e-12))

    def bandwidth(self) -> float | None:
        """-3 dB bandwidth (Hz), None if the gain never drops that far."""
        below = np.nonzero(self.gain_db < -3.0)[0]
        return float(self.freq[below[0]]) if len(below) else None

    def delay_estimate(self, f_max: float | None = None) -> float:
        """Pure delay from the phase slope at low frequency (s)."""
        m = self.coherence > 0.8
        if f_max is not None:
            m &= self.freq <= f_max
        if m.sum() < 3:
            return float("nan")
        slope = np.polyfit(self.freq[m], np.radians(self.phase[m]), 1)[0]
        return float(-slope / (2 * np.pi))


def _resample(rec: Recording, rate: float | None = None):
    rate = rate or rec.rate
    t = np.arange(rec.t[0], rec.t[-1], 1.0 / rate)
    return t, np.interp(t, rec.t, rec.q_cmd), np.interp(t, rec.t, rec.q), rate


def frequency_response(rec: Recording, f_min: float = 0.1, f_max: float | None = None,
                       segment: float = 4.0, n_points: int = 40) -> FrequencyResponse:
    """Welch estimate H = S_yx / S_xx (command -> measured position) with
    50 % overlapping Hann segments, reported on ``n_points`` log-spaced bins."""
    t, x, y, rate = _resample(rec)
    x, y = x - x.mean(), y - y.mean()
    nseg = int(min(len(t), segment * rate))
    step = max(1, nseg // 2)
    win = np.hanning(nseg)
    Sxx = Syy = Sxy = 0
    for s in range(0, len(t) - nseg + 1, step):
        X = np.fft.rfft(win * x[s : s + nseg])
        Y = np.fft.rfft(win * y[s : s + nseg])
        Sxx = Sxx + np.abs(X) ** 2
        Syy = Syy + np.abs(Y) ** 2
        Sxy = Sxy + Y * np.conj(X)
    f = np.fft.rfftfreq(nseg, 1.0 / rate)
    f_max = f_max or rate / 4
    H = Sxy / np.maximum(Sxx, 1e-20)
    coh = np.abs(Sxy) ** 2 / np.maximum(Sxx * Syy, 1e-20)
    edges = np.geomspace(max(f_min, f[1]), f_max, n_points + 1)
    fb, gb, pb, cb = [], [], [], []
    phase_all = np.degrees(np.unwrap(np.angle(H)))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if not m.any():
            continue
        w = Sxx[m]
        fb.append(np.sqrt(lo * hi))
        gb.append(np.average(np.abs(H[m]), weights=w))
        pb.append(np.average(phase_all[m], weights=w))
        cb.append(np.average(coh[m], weights=w))
    return FrequencyResponse(np.array(fb), np.array(gb), np.array(pb), np.array(cb))


# ----------------------------------------------------------------------------- step metrics
def step_metrics(rec: Recording) -> dict[str, float]:
    """Dead time, T63, T90, overshoot of the first step in the command."""
    dc = np.diff(rec.q_cmd)
    k = int(np.argmax(np.abs(dc) > 1e-6))
    if abs(dc[k]) < 1e-6:
        raise ValueError("no step found in q_cmd")
    t_step, amp = rec.t[k + 1], dc[k]
    base = rec.q[: k + 1].mean()
    after = rec.t >= t_step
    r = (rec.q[after] - base) / amp
    ta = rec.t[after] - t_step

    def first(level):
        i = np.nonzero(r >= level)[0]
        return float(ta[i[0]]) if len(i) else float("nan")

    return {"dead_time": first(0.05), "t63": first(0.632), "t90": first(0.9),
            "overshoot": float(max(0.0, r.max() - 1.0)), "final": float(r[ta > ta[-1] - 0.3].mean())}


# ----------------------------------------------------------------------------- fitting
def nelder_mead(f, x0, step=0.3, iters=400, tol=1e-6):
    """Small dependency-free Nelder-Mead (minimises f over R^n)."""
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + step * np.eye(n)[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + tol):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


DEFAULT_FREE = ("kp", "kd", "inertia", "friction", "delay")

# physically sensible search box for a 30 kg*cm hobby servo on a ~100 g leg segment
BOUNDS = {
    "kp": (0.5, 200.0),
    "kd": (0.005, 5.0),
    "inertia": (2e-4, 0.05),
    "friction": (1e-4, 1.0),
    "viscous": (1e-5, 2.0),
    "delay": (1e-4, 0.08),
    "stall": (0.3, 5.0),
    "v_max": (1.0, 15.0),
    "tau_ext": (-2.0, 2.0),
}


def fit_model(recs: list[Recording], init: ServoModel | None = None, free=DEFAULT_FREE,
              iters: int = 400, max_rate: float = 250.0) -> tuple[ServoModel, dict]:
    """Fit the free parameters (log space, so they stay positive) to minimise
    the position RMS error over all recordings. Returns (model, report)."""
    base = init or ServoModel()
    data = []
    for r in recs:
        if r.rate > max_rate * 1.05:  # decimate for speed
            t = np.arange(r.t[0], r.t[-1], 1.0 / max_rate)
            data.append((t, np.interp(t, r.t, r.q_cmd), np.interp(t, r.t, r.q)))
        else:
            data.append((r.t, r.q_cmd, r.q))
    x0 = np.log([max(getattr(base, k), 1e-4) for k in free])

    def make(x):
        m = ServoModel(**base.as_dict())
        for k, v in zip(free, np.exp(x)):
            setattr(m, k, float(v))
        return m

    lo = np.log([BOUNDS[k][0] for k in free])
    hi = np.log([BOUNDS[k][1] for k in free])
    x0 = np.clip(x0, lo, hi)

    def cost(x):
        if np.any(x < lo) or np.any(x > hi):
            return 1e6
        m = make(x)
        err = 0.0
        n = 0
        for t, qc, q in data:
            qs, _, _ = m.simulate(t, qc, q0=q[0])
            if not np.all(np.isfinite(qs)):
                return 1e6
            err += float(np.sum((qs - q) ** 2))
            n += len(t)
        return err / n

    rms0 = np.sqrt(cost(x0))
    x, c = nelder_mead(cost, x0, iters=iters)
    model = make(x)
    report = {"rms_before_deg": float(np.degrees(rms0)), "rms_after_deg": float(np.degrees(np.sqrt(c))),
              "free": list(free), "recordings": [r.meta.get("signal", "?") for r in recs]}
    return model, report
