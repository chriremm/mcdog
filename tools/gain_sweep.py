#!/usr/bin/env python3
"""PWM gain sweep on the robot held in the air: for every (kp, kd) set the joints run a sine sweep,
steps and the wave emote, every control cycle is recorded; then frequency response, step response
and tracking per set and joint type.

    python3 tools/gain_sweep.py run --out ~/act_tests/sweep          # on the Pi, mcdog running, mode idle
    python3 tools/gain_sweep.py analyze ~/act_tests/sweep.npz

The gains are changed live (servo_bridge parameters pwm_kp / pwm_kd / pwm_backemf), the joints are
excited through policy_node ~/pose (stand mode, pose_rate raised for the sweep). Robot held in the
air, legs free: every joint moves around the stand pose, at most +-4 deg, diagonal leg pairs in
opposite directions. Afterwards the default gains are restored and the robot sits down. A stop
(E-STOP, mode not stand/pose) or a joint that starts to oscillate on its own ends the run with the
default gains; the data is saved every 2 s. Gains and the stability limit: docs/sim2real.md#pwm-controller-on-the-pi.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actuator_test import JOINTS, load  # noqa: E402

SETS = [(3.64, 0.64), (4.4, 0.77), (5.5, 1.0), (7.0, 1.3), (9.0, 1.6)]
SWEEP_S, F0, F1 = 16.0, 0.5, 4.0      # constant-velocity chirp, F0 -> F1 Hz
V_PEAK, A_MAX = 0.6, math.radians(4)  # rad/s peak joint speed, largest amplitude
STEP_A, STEP_S, STEP_EDGE = math.radians(3), 6.0, 0.06   # +-3 deg, 1 Hz, 60 ms cosine edges
# legs in diagonal pairs against each other: the body held in the hand gets little net force
LEG_SIGN = {"LF": 1.0, "RH": 1.0, "RF": -1.0, "LH": -1.0}
# instability watch: any joint whose duty changes sign this often in 0.3 s at this mean |duty|
# (a 4 Hz sweep gives ~3 changes; a PD limit cycle at 10-20 Hz 6-12)
UNSTABLE_FLIPS, UNSTABLE_DUTY, WATCH_S = 7, 0.08, 0.3
SAVE_EVERY = 2.0   # s: a power cut loses at most this (lost a whole sweep that way, 2026-11-07)


def chirp(t: np.ndarray) -> np.ndarray:
    """Amplitude falls with 1/f (constant peak speed V_PEAK), faded in and out over 1 s."""
    k = (F1 - F0) / SWEEP_S
    f = F0 + k * t
    phase = 2 * math.pi * (F0 * t + 0.5 * k * t**2)
    amp = np.minimum(V_PEAK / (2 * math.pi * f), A_MAX)
    fade = np.clip(np.minimum(t, SWEEP_S - t) / 1.0, 0, 1)
    return amp * fade * np.sin(phase)


def square(t: np.ndarray) -> np.ndarray:
    """+-STEP_A every 0.5 s with STEP_EDGE cosine edges (no hammer blows), 0 at start and end."""
    ph = t % 1.0
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip(ph / STEP_EDGE, 0, 1))
    down = 0.5 - 0.5 * np.cos(np.pi * np.clip((ph - 0.5) / STEP_EDGE, 0, 1))
    y = STEP_A * (2 * (up - down) - 1) * (t > 0.5) * (t < STEP_S - 0.5)
    return y


def unstable(rows: list, n_joints: int = 12) -> str | None:
    """Joint name if the newest WATCH_S of control cycles look like a limit cycle, else None."""
    if len(rows) < 30:
        return None
    t_new = rows[-1][0]
    recent = [r for r in rows[-120:] if r[0] > t_new - WATCH_S]
    if len(recent) < 30:
        return None
    a = np.array(recent)
    for j in range(n_joints):
        duty = a[:, 3 + 5 * j + 3]
        flips = int(np.sum(np.diff(np.sign(duty)) != 0))
        if flips >= UNSTABLE_FLIPS and np.abs(duty).mean() > UNSTABLE_DUTY:
            return f"{JOINTS[j]}: duty changed sign {flips}x in {WATCH_S} s at |duty| {np.abs(duty).mean():.2f}"
    return None


# ------------------------------------------------------------------------------ recording
def run(out: str, sets=SETS) -> None:
    import threading

    import rclpy
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String
    from std_srvs.srv import Trigger

    from mcdog.config import load_config

    cfg = load_config()
    stand = cfg.pose("stand")
    sign = {nme: LEG_SIGN[nme.split("_")[0]] for nme in stand}
    rows, cmds, events = [], [], []
    rclpy.init()
    n = rclpy.create_node("gain_sweep")
    st = {"mode": None}
    n.create_subscription(Float64MultiArray, "servo_bridge/actuator",
                          lambda m: rows.append([time.time(), *m.data]), 500)
    n.create_subscription(JointState, "joint_commands", lambda m: cmds.append([time.time(), *m.position]),
                          qos_profile_sensor_data)
    n.create_subscription(String, "policy_node/mode", lambda m: st.__setitem__("mode", m.data), 10)
    pub_pose = n.create_publisher(JointState, "policy_node/pose", 10)
    pub_emote = n.create_publisher(String, "policy_node/emote", 10)
    trig = {m: n.create_client(Trigger, f"policy_node/{m}") for m in ("stand", "sit")}
    par = {node: n.create_client(SetParameters, f"{node}/set_parameters") for node in ("servo_bridge", "policy_node")}
    path = Path(out).expanduser().with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        np.savez(path, act=np.array(list(rows)), cmd=np.array(list(cmds)) if cmds else np.zeros((0, 13)),
                 events=np.array(list(events), dtype=object))

    saving = {"on": True}

    def saver():   # own thread: a save takes ~50 ms, the 50 Hz pose stream must not wait for it
        while saving["on"]:
            time.sleep(SAVE_EVERY)
            try:
                save()
            except Exception:  # noqa: BLE001 - next try in SAVE_EVERY
                pass

    def spin(sec):
        t1 = time.time() + sec
        while time.time() < t1:
            rclpy.spin_once(n, timeout_sec=0.002)

    def call(cli, req, what):
        cli.wait_for_service(timeout_sec=2.0)
        fut = cli.call_async(req)
        t1 = time.time() + 3.0
        while not fut.done() and time.time() < t1:
            rclpy.spin_once(n, timeout_sec=0.005)
        if not fut.done():
            raise RuntimeError(f"{what}: no answer")
        return fut.result()

    def set_params(node, values):
        req = SetParameters.Request(parameters=[
            Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))
            for k, v in values.items()])
        res = call(par[node], req, f"{node} set_parameters")
        bad = [r.reason for r in res.results if not r.successful]
        if bad:
            raise RuntimeError(f"{node}: {bad}")

    def event(what):
        events.append([time.time(), what])
        print(f"{time.strftime('%H:%M:%S')} {what}", flush=True)

    def ok():
        return st["mode"] in ("stand", "pose", "standing_up") or (st["mode"] or "").startswith("emote")

    def watch():
        if not ok():
            raise RuntimeError(f"mode {st['mode']} - stopped")
        bad = unstable(rows)
        if bad:
            raise RuntimeError(f"unstable, {bad}")

    def play(sig, dur, label):
        event(label)
        t0 = time.time()
        while (t := time.time() - t0) < dur:
            watch()
            off = float(sig(np.array([t]))[0])
            msg = JointState(name=list(stand), position=[float(q + sign[k] * off) for k, q in stand.items()])
            pub_pose.publish(msg)
            spin(0.02)   # 50 Hz, like the policy

    def hold(sec):
        t1 = time.time() + sec
        while time.time() < t1:
            watch()
            spin(0.02)

    t_wait = time.time() + 6.0   # ROS discovery takes a few seconds on the Pi
    while st["mode"] is None and time.time() < t_wait:
        spin(0.1)
    if st["mode"] != "idle":
        sys.exit(f"policy_node mode is {st['mode']!r}, expected 'idle' - not starting")
    pw = cfg.raw["control"].get("pwm") or {}
    defaults = (float(pw.get("kp", 3.64)), float(pw.get("kd", 0.64)))   # restored at the end
    threading.Thread(target=saver, daemon=True).start()
    try:
        call(trig["stand"], Trigger.Request(), "stand")
        spin(4.0)
        for kp, kd in sets:
            set_params("servo_bridge", {"pwm_kp": kp, "pwm_kd": kd, "pwm_backemf": 1.0})
            event(f"gains kp {kp} kd {kd}")
            hold(2.0)
            set_params("policy_node", {"pose_rate": 15.0})
            play(chirp, SWEEP_S, f"sweep kp {kp} kd {kd}")
            play(square, STEP_S, f"steps kp {kp} kd {kd}")
            set_params("policy_node", {"pose_rate": 1.5})
            call(trig["stand"], Trigger.Request(), "stand")   # ends the pose mode (short ramp back)
            hold(2.5)
            event(f"wave kp {kp} kd {kd}")
            pub_emote.publish(String(data="wave"))
            hold(14.0)
            event(f"end kp {kp} kd {kd}")
    except (KeyboardInterrupt, Exception) as e:  # noqa: BLE001 - whatever ends it: safe gains, keep the data
        try:   # the default gains first, before anything else
            set_params("servo_bridge", {"pwm_kp": defaults[0], "pwm_kd": defaults[1], "pwm_backemf": 1.0})
        except Exception:  # noqa: BLE001
            pass
        event(f"aborted: {type(e).__name__}: {e}")
    finally:
        try:
            set_params("policy_node", {"pose_rate": 1.5})
            set_params("servo_bridge", {"pwm_kp": defaults[0], "pwm_kd": defaults[1], "pwm_backemf": 1.0})
            event("default gains")
            if st["mode"] not in ("idle", None):
                call(trig["sit"], Trigger.Request(), "sit")
                spin(5.0)
        except Exception as e:  # noqa: BLE001
            event(f"cleanup failed: {e}")
        saving["on"] = False
        save()
        print(f"{path}: {len(rows)} control cycles")


# ------------------------------------------------------------------------------- analysis
def frf(x: np.ndarray, y: np.ndarray, t: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gain and phase (deg) of y over x at ``freqs``: correlation with sine/cosine over sliding windows
    of 3 periods (the chirp passes every frequency once)."""
    gain, phase = [], []
    f_inst = F0 + (F1 - F0) / SWEEP_S * (t - t[0])
    for f in freqs:
        m = np.abs(f_inst - f) < max(f * 0.15, 0.15)
        if m.sum() < 30:
            gain.append(np.nan)
            phase.append(np.nan)
            continue
        tt = t[m]
        e = np.exp(-2j * np.pi * f * tt)
        X, Y = np.sum((x[m] - x[m].mean()) * e), np.sum((y[m] - y[m].mean()) * e)
        h = Y / X
        gain.append(abs(h))
        phase.append(math.degrees(np.angle(h)))
    return np.array(gain), np.array(phase)


def analyze(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    t, qt, q, qd, duty, _ = load(path)
    a0 = d["act"]
    t = t + np.median(a0[:, 0] - a0[:, 1])       # wall clock like the events
    ev = [(float(e[0]), str(e[1])) for e in d["events"]]
    freqs = np.array([0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    res = {}
    for i, (te, what) in enumerate(ev):
        if not what.startswith(("sweep", "steps", "wave")):
            continue
        t_end = ev[i + 1][0] if i + 1 < len(ev) else t[-1]
        m = (t > te + 0.1) & (t < t_end)
        label = " ".join(what.split()[1:])
        r = res.setdefault(label, {})
        for typ in ("HAA", "HFE", "KFE"):
            idx = [k for k, nme in enumerate(JOINTS) if nme.endswith(typ)]
            out = r.setdefault(typ, {})
            if what.startswith("sweep"):
                gs, ps = zip(*(frf(qt[m, k], q[m, k], t[m], freqs) for k in idx))
                g, p = np.nanmean(gs, 0), np.nanmean(ps, 0)
                out["gain_db"] = {f"{f:g}Hz": round(20 * math.log10(v), 1) for f, v in zip(freqs, g) if v > 0}
                out["phase_deg"] = {f"{f:g}Hz": round(v) for f, v in zip(freqs, p) if not np.isnan(v)}
                out["peak_db"] = round(float(20 * np.log10(np.nanmax(g))), 1)
                below = [f for f, v in zip(freqs, g) if v < 10 ** (-3 / 20)]
                out["bandwidth_hz"] = below[0] if below else f">{freqs[-1]:g}"
                out["sweep_duty_jump"] = round(float(np.std(np.diff(duty[m][:, idx], axis=0))), 3)
            elif what.startswith("steps"):
                # edges at known times (square(): every 0.5 s from 0.5 s on, before STEP_S - 0.5):
                # level before = mean of the last 50 ms, level after = the target 0.4 s later
                rise, over, reached = [], [], []
                tm = t[m] - te
                for k in idx:
                    tgt, qq = qt[m, k], q[m, k]
                    for te_ in np.arange(1.0, STEP_S - 0.5, 0.5):
                        pre = (tm > te_ - 0.05) & (tm < te_)
                        post = (tm >= te_) & (tm < te_ + 0.45)
                        if pre.sum() < 5 or post.sum() < 50:
                            continue
                        q0 = qq[pre].mean()
                        q1 = tgt[post][-1]
                        if abs(q1 - q0) < STEP_A:
                            continue
                        y = (qq[post] - q0) / (q1 - q0)
                        reached.append(y[-10:].mean() * 100)   # friction: small steps stop short
                        if np.any(y > 0.9):
                            rise.append((tm[post][np.argmax(y > 0.9)] - te_) * 1e3)
                            over.append(max(0.0, (y.max() - 1) * 100))
                out["step_reached_pct"] = round(float(np.median(reached)), 0) if reached else None
                out["t90_ms"] = round(float(np.median(rise)), 0) if rise else None
                out["overshoot_pct"] = round(float(np.median(over)), 1) if over else None
            else:
                out["wave_lag_deg"] = round(float(np.degrees(np.abs(qt[m][:, idx] - q[m][:, idx]).mean())), 2)
                out["wave_duty_jump"] = round(float(np.std(np.diff(duty[m][:, idx], axis=0))), 3)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--sets", help='e.g. "3.64,0.64 7,1.3" (kp,kd pairs)')
    sub.add_parser("analyze").add_argument("npz")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if args.sets:
            sets = [tuple(float(v) for v in s.split(",")) for s in args.sets.split()]
        else:   # the presets of config/robot.yaml, else SETS
            from mcdog.config import load_config
            pre = (load_config().raw.get("control", {}).get("pwm", {}) or {}).get("presets") or []
            sets = [(float(x["kp"]), float(x["kd"])) for x in pre if float(x.get("backemf", 1.0)) == 1.0] or SETS
        run(args.out, sets)
    else:
        print(json.dumps(analyze(args.npz), indent=1))


if __name__ == "__main__":
    main()
