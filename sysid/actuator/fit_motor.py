#!/usr/bin/env python3
"""Actuator model for the PWM drive mode from the recordings of tools/actuator_excite.py.

    python sysid/actuator/fit_motor.py logs/actuator_data/npz [--plots out_dir]

1. Motor current (is a network worth it?): |I| from duty, voltage and joint speed.
   a) DC motor:  |I| = |a * duty * V - b * qd| + i0     (per joint type, sensor lag searched)
   b) MLP (Hwangbo et al. 2019 style): history of duty, qd, position error, V -> |I|
   Trained on air + stand + updown, tested on walk (and the other way round).
   From a, b: no-load speed at duty 1 / 12 V, v0 = 12 a / b.
2. Joint dynamics in the air (no contacts), per joint, with u = duty * V/12 - qd / v0:
       qdd = (K/J) u - (Fc/J) sign(qd) - (fv/J) qd + gravity terms (sin q, cos q) + c
   K = stall torque at 12 V (datasheet 2.94 N*m) fixes the scale -> J (reflected inertia incl.
   the leg), Fc (Coulomb friction), fv (viscous friction). Actuation delay searched (0-50 ms).
RF_HFE is left out (mechanical play, 2026-11-07).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

STALL = 2.94
EXCLUDE = {"RF_HFE"}


def load(folder: Path):
    runs = []
    for f in sorted(folder.glob("*.npz")):
        d = dict(np.load(f, allow_pickle=True))
        d["phase"] = str(d["phase"])
        d["names"] = [str(n) for n in d["joint_names"]]
        dt = np.diff(d["t"])
        d["dt"] = float(np.median(dt))
        runs.append(d)
    return runs


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def active(d):
    """Samples with the torque on (duty not exactly 0 for all joints)."""
    return np.any(d["duty"] != 0.0, axis=1)


# ------------------------------------------------------------------ 1. current
def current_rows(runs, jtype, lag):
    X, Y, P = [], [], []
    for d in runs:
        m = active(d)
        for i, n in enumerate(d["names"]):
            if not n.endswith(jtype) or n in EXCLUDE:
                continue
            duty, qd, cur, v = d["duty"][:, i], d["qd"][:, i], d["current"][:, i], d["volt"]
            if lag:
                duty, qd, v, cur, mm = duty[:-lag], qd[:-lag], v[:-lag], cur[lag:], m[:-lag]
            else:
                mm = m
            X.append(np.stack([duty, qd, v], 1)[mm]); Y.append(cur[mm]); P += [d["phase"]] * int(mm.sum())
    return np.concatenate(X), np.concatenate(Y), np.array(P)


def dc_current(p, X):
    a, b, i0 = p
    return np.abs(a * X[:, 0] * X[:, 2] - b * X[:, 1]) + i0


def fit_dc(X, Y):
    r = least_squares(lambda p: dc_current(p, X) - Y, x0=[0.2, 0.3, 0.02], bounds=([0, 0, -1], [5, 5, 1]),
                      loss="soft_l1", f_scale=0.1)
    return r.x


def mlp_features(d, i, H):
    duty, qd, err, v = d["duty"][:, i], d["qd"][:, i], d["q_target"][:, i] - d["q"][:, i], d["volt"]
    cols = []
    for k in range(H):
        cols += [np.roll(duty, k), np.roll(qd, k) / 5.0, np.roll(err, k) * 3.0]
    cols.append((v - 12.0))
    return np.stack(cols, 1)[H:], d["current"][H:, i], active(d)[H:]


def mlp_data(runs, phases, H=6):
    X, Y = [], []
    for d in runs:
        if d["phase"] not in phases:
            continue
        for i, n in enumerate(d["names"]):
            if n in EXCLUDE:
                continue
            x, y, m = mlp_features(d, i, H)
            onehot = np.zeros((len(x), 3)); onehot[:, ["HAA", "HFE", "KFE"].index(n[-3:])] = 1
            X.append(np.hstack([x, onehot])[m]); Y.append(y[m])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def train_mlp(X, Y, Xt, Yt, epochs=3000):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.Softsign(), torch.nn.Linear(64, 64),
                              torch.nn.Softsign(), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    x, y = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)[:, None]
    for _ in range(epochs):
        idx = torch.randint(0, len(x), (8192,), device=dev)
        loss = torch.nn.functional.mse_loss(net(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = net(torch.tensor(Xt, device=dev)).cpu().numpy()[:, 0]
    return r2(Yt, p)


# ------------------------------------------------------------------ 2. dynamics
def dynamics_fit(d, i, v0, lag, win=11):
    dt = d["dt"]
    qd = savgol_filter(d["qd"][:, i], win, 2)
    qdd = savgol_filter(d["qd"][:, i], win, 2, deriv=1, delta=dt)
    q, duty, v = d["q"][:, i], d["duty"][:, i], d["volt"]
    if lag:
        duty, v = np.roll(duty, lag), np.roll(v, lag)
    u = duty * v / 12.0 - qd / v0
    m = active(d) & (np.arange(len(q)) > lag + win)
    A = np.stack([u, -np.tanh(qd / 0.05), -qd, np.sin(q), np.cos(q), np.ones_like(q)], 1)[m]
    w, *_ = np.linalg.lstsq(A, qdd[m], rcond=None)
    return w, r2(qdd[m], A @ w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None, help="write the fitted model as JSON")
    args = ap.parse_args()
    runs = load(args.folder)
    print("runs:", ", ".join(f"{d['phase']} {len(d['t'])} @ {1 / d['dt']:.0f} Hz" for d in runs))
    train_ph, test_ph = {"air", "stand", "updown"}, {"walk"}
    model = {"source": str(args.folder), "joint_types": {}}

    print("\n=== 1. motor current |I| (A): DC formula vs MLP, test = walk ===")
    v0s = {}
    for jt in ("HAA", "HFE", "KFE"):
        best = None
        for lag in range(0, 9):
            X, Y, P = current_rows(runs, jt, lag)
            tr, te = np.isin(P, list(train_ph)), np.isin(P, list(test_ph))
            p = fit_dc(X[tr], Y[tr])
            s = r2(Y[te], dc_current(p, X[te]))
            if best is None or s > best[0]:
                best = (s, lag, p, r2(Y[tr], dc_current(p, X[tr])))
        s, lag, (a, b, i0), s_tr = best
        v0 = 12 * a / b
        v0s[jt] = v0
        print(f"{jt}: DC  R2 test {s:.3f} (train {s_tr:.3f}), sensor lag {lag} samples, a {a:.3f} A/V, "
              f"b {b:.3f} A*s/rad, i0 {i0 * 1e3:.0f} mA -> stall current {12 * a:.2f} A, no-load speed {v0:.2f} rad/s")
        model["joint_types"][jt] = {"a_A_per_V": a, "b_A_s_per_rad": b, "i0_A": i0, "current_lag_samples": lag,
                                    "no_load_speed_rad_s": v0, "stall_current_A": 12 * a, "r2_current_test": s}
    Xtr, Ytr = mlp_data(runs, train_ph)
    Xte, Yte = mlp_data(runs, test_ph)
    s_mlp = train_mlp(Xtr, Ytr, Xte, Yte)
    s_mlp_rev = train_mlp(Xte, Yte, Xtr, Ytr)
    print(f"MLP (all joint types, 6-step history): R2 test {s_mlp:.3f}; trained on walk, tested on the rest {s_mlp_rev:.3f}")
    model["mlp_r2_current_test"] = s_mlp

    print("\n=== 2. joint dynamics in the air (K = stall torque 2.94 N*m at duty 1, 12 V) ===")
    air = [d for d in runs if d["phase"] == "air"][0]
    print("joint    lag ms  R2(qdd)  J kg*m^2  Fc N*m  fv N*m*s/rad")
    per_type = {"HAA": [], "HFE": [], "KFE": []}
    for i, n in enumerate(air["names"]):
        if n in EXCLUDE:
            continue
        jt = n[-3:]
        fits = [(dynamics_fit(air, i, v0s[jt], lag), lag) for lag in range(0, 9)]
        (w, s), lag = max(fits, key=lambda f: f[0][1])
        J = STALL / w[0]
        Fc, fv = w[1] * J, w[2] * J
        per_type[jt].append((J, Fc, fv, lag * air["dt"]))
        print(f"{n:8} {lag * air['dt'] * 1e3:6.0f} {s:8.3f} {J:9.4f} {Fc:7.3f} {fv:9.3f}")
    for jt, rows in per_type.items():
        r = np.median(np.array(rows), 0)
        model["joint_types"][jt].update({"inertia_kg_m2": r[0], "coulomb_friction_Nm": r[1],
                                         "viscous_friction_Nms_per_rad": r[2], "delay_s": r[3]})
        print(f"{jt} median: J {r[0]:.4f}, Fc {r[1]:.3f}, fv {r[2]:.3f}, delay {r[3] * 1e3:.0f} ms, "
              f"no-load speed {v0s[jt]:.2f} rad/s")
    if args.out:
        args.out.write_text(json.dumps(model, indent=2, default=float))
        print(f"\nmodel -> {args.out}")


if __name__ == "__main__":
    main()
