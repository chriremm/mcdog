"""tools/gain_sweep.py: excitation signals, the instability watch and the analysis (no robot)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import gain_sweep as g  # noqa: E402


def _rows(f: float, amp: float, rate: float = 220.0, dur: float = 0.5) -> list:
    """Fake servo_bridge/actuator rows: every joint's duty a sine of frequency f."""
    return [[t, t, 12.0] + [0.0, 0.0, 0.0, amp * math.sin(2 * math.pi * f * t), 0.0] * 12
            for t in np.arange(0, dur, 1 / rate)]


def test_signals_stay_small_and_slow():
    t = np.arange(0, g.SWEEP_S, 0.02)
    c = g.chirp(t)
    assert np.abs(c).max() <= g.A_MAX + 1e-9
    assert np.abs(np.diff(c)).max() / 0.02 <= g.V_PEAK * 1.05
    s = g.square(np.arange(0, g.STEP_S, 0.02))
    assert np.abs(s).max() <= g.STEP_A + 1e-9 and s[0] == 0 and s[-1] == 0


def test_instability_watch():
    assert g.unstable(_rows(4.0, 0.3)) is None          # the sweep itself
    assert g.unstable(_rows(15.0, 0.03)) is None        # chatter at almost no duty
    assert "duty changed sign" in g.unstable(_rows(15.0, 0.2))   # a limit cycle


def test_analysis_on_a_simulated_joint(tmp_path):
    """Second-order joint (kp 3.64, kd 0.64, J 0.035): gain at 2 Hz and the step as in theory."""
    kp, kd, J, dt = 3.64, 0.64, 0.035, 1 / 220
    rows, ev, tt, q, v = [], [], 0.0, 0.0, 0.0
    segments = ((g.chirp, g.SWEEP_S, "sweep kp 3.64 kd 0.64"), (g.square, g.STEP_S, "steps kp 3.64 kd 0.64"))
    for sig, dur, label in segments:
        ev.append((1000 + tt, label))
        t0 = tt
        while tt - t0 < dur:
            qt = float(sig(np.array([tt - t0]))[0])
            v += (kp * (qt - q) - kd * v) / J * dt
            q += v * dt
            rows.append([1000 + tt, tt, 12.0] + [qt, q, v, 0.01, 0.0] * 12)
            tt += dt
    ev.append((1000 + tt, "end"))
    path = tmp_path / "s.npz"
    np.savez(path, act=np.array(rows), cmd=np.zeros((0, 13)), events=np.array(ev, dtype=object))
    r = g.analyze(str(path))["kp 3.64 kd 0.64"]["KFE"]
    w = 2 * math.pi * 2.0
    theory = 20 * math.log10(abs(kp / (-J * w**2 + 1j * kd * w + kp)))
    assert abs(r["gain_db"]["2Hz"] - theory) < 1.0
    assert r["step_reached_pct"] >= 90 and r["overshoot_pct"] < 5   # t90 ~360 ms: 95 % after 0.45 s
