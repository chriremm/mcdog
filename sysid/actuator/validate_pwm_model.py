#!/usr/bin/env python3
"""Check of the PWM joint model in the air (sysid/actuator/fit_motor.py, part 2):
1. delay: fit with the velocity from the servo (Present_Velocity) and from the position
   (Savitzky-Golay on q) - is the delay in the actuation or in the reported velocity?
2. one model for all: qdd = (K u_delayed - D qd - Fc sign(qd) + gravity) / J with u = duty V/12,
   fit on the first 70 % of the air recording, open-loop simulation of 0.5 s windows on the last
   30 % (from the measured state, duty replayed) -> position error after 0.25 / 0.5 s.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

K, EXCL = 2.94, {"RF_HFE"}
d = dict(np.load(sorted(Path(sys.argv[1]).glob("*_air.npz"))[0], allow_pickle=True))
names = [str(n) for n in d["joint_names"]]
dt = float(np.median(np.diff(d["t"])))
act = np.any(d["duty"] != 0, 1)
N = len(d["t"]); split = int(0.7 * N)


def design(i, lag, vel_from_pos, sl):
    q = d["q"][:, i]
    qd = savgol_filter(q, 11, 2, deriv=1, delta=dt) if vel_from_pos else savgol_filter(d["qd"][:, i], 11, 2)
    qdd = savgol_filter(q, 15, 3, deriv=2, delta=dt) if vel_from_pos else savgol_filter(d["qd"][:, i], 11, 2, deriv=1, delta=dt)
    u = np.roll(d["duty"][:, i] * d["volt"] / 12.0, lag)
    A = np.stack([u, -qd, -np.tanh(qd / 0.05), np.sin(q), np.cos(q), np.ones(N)], 1)
    m = act & (np.arange(N) > 20)
    m[:sl.start or 0] = False
    if sl.stop:
        m[sl.stop:] = False
    return A[m], qdd[m]


print("1. best delay (ms) with velocity from the servo vs from the position")
for i, n in enumerate(names):
    if n in EXCL:
        continue
    res = []
    for vp in (False, True):
        sc = []
        for lag in range(0, 9):
            A, y = design(i, lag, vp, slice(None))
            w, *_ = np.linalg.lstsq(A, y, rcond=None)
            sc.append(1 - np.sum((y - A @ w) ** 2) / np.sum((y - y.mean()) ** 2))
        res.append((int(np.argmax(sc)) * dt * 1e3, max(sc)))
    print(f"  {n:8} servo velocity: {res[0][0]:4.0f} ms R2 {res[0][1]:.2f}   position-derived: {res[1][0]:4.0f} ms R2 {res[1][1]:.2f}")

print("2. open-loop 0.5 s windows on the held-out 30 % (velocity from position, delay per joint)")
for i, n in enumerate(names):
    if n in EXCL:
        continue
    best = None
    for lag in range(0, 9):
        A, y = design(i, lag, True, slice(0, split))
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        if best is None or np.sum((y - A @ w) ** 2) < best[0]:
            best = (np.sum((y - A @ w) ** 2), lag, w)
    _, lag, w = best
    J = K / w[0]
    q_all, duty, volt = d["q"][:, i], d["duty"][:, i], d["volt"]
    qd_all = savgol_filter(q_all, 11, 2, deriv=1, delta=dt)
    errs25, errs50, base50 = [], [], []
    H = int(0.5 / dt)
    for s in range(split + 20, N - H, H):
        if not act[s:s + H].all():
            continue
        q, qd = q_all[s], qd_all[s]
        for k in range(H):
            u = duty[s + k - lag] * volt[s + k - lag] / 12.0
            qdd = w[0] * u - w[1] * qd - w[2] * np.tanh(qd / 0.05) + w[3] * np.sin(q) + w[4] * np.cos(q) + w[5]
            qd += qdd * dt; q += qd * dt
            if k == H // 2:
                errs25.append(abs(q - q_all[s + k + 1]))
        errs50.append(abs(q - q_all[s + H])); base50.append(abs(q_all[s] - q_all[s + H]))
    print(f"  {n:8} delay {lag * dt * 1e3:3.0f} ms J {J:.4f} D {w[1] * J:.3f} Fc {w[2] * J:+.3f} | "
          f"error 0.25 s {np.degrees(np.median(errs25)):4.1f} deg, 0.5 s {np.degrees(np.median(errs50)):4.1f} deg "
          f"(motion in 0.5 s {np.degrees(np.median(base50)):4.1f} deg, {len(errs50)} windows)")
