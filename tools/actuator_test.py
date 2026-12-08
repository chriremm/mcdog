#!/usr/bin/env python3
"""Repeatable actuator test on the robot: stand, a fixed emote sequence, sit - and every PWM
control cycle recorded from /servo_bridge/actuator (target, position, velocity, duty, current).

    python3 tools/actuator_test.py run   --out ~/act_tests/before      # on the Pi, mcdog running, mode idle
    python3 tools/actuator_test.py stats ~/act_tests/before.npz         # anywhere
    python3 tools/actuator_test.py compare before.npz after.npz
    python3 tools/actuator_test.py record --out ~/act_tests/walk --seconds 300   # passive: only records
    python3 tools/walk_analysis.py ~/act_tests/web_<time>.npz                    # how well the joints follow

No walking: stand, emotes (wave, bow, nod, wave), sit. The robot must stand on its feet or hang on
the stand. Metrics per joint (docs/sim2real.md#pwm-controller-on-the-pi):
  loop      control loop rate, cycle time p50 / p95 / max
  motion    while the target moves (> 0.15 rad/s): share of cycles with velocity 0 ("stuck",
            stick-slip), number of stick phases, mean lag |target - position|
  hold      while the target is still: position wobble (std of the 0.1 s high-pass), duty chatter
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

JOINTS = ["LF_HAA", "LF_HFE", "LF_KFE", "RF_HAA", "RF_HFE", "RF_KFE",
          "LH_HAA", "LH_HFE", "LH_KFE", "RH_HAA", "RH_HFE", "RH_KFE"]
SEQUENCE = [("stand", 8.0), ("wave", 14.0), ("bow", 14.0), ("nod", 10.0), ("wave", 14.0), ("sit", 6.0)]


# ------------------------------------------------------------------------------ recording
def run(out: str) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String
    from std_srvs.srv import Trigger

    rows, cmds, events = [], [], []

    class Rec(Node):
        def __init__(self):
            super().__init__("actuator_test")
            self.create_subscription(Float64MultiArray, "servo_bridge/actuator",
                                     lambda m: rows.append([time.time(), *m.data]), 200)
            self.create_subscription(JointState, "joint_commands",
                                     lambda m: cmds.append([time.time(), *m.position]), qos_profile_sensor_data)
            self.mode = None
            self.create_subscription(String, "policy_node/mode", lambda m: setattr(self, "mode", m.data), 10)
            self.pub_emote = self.create_publisher(String, "policy_node/emote", 10)
            self.cli = {m: self.create_client(Trigger, f"policy_node/{m}") for m in ("stand", "sit")}

    rclpy.init()
    n = Rec()
    t_end = time.time() + 3.0
    while time.time() < t_end and n.mode is None:
        rclpy.spin_once(n, timeout_sec=0.05)
    if n.mode != "idle":
        sys.exit(f"policy_node mode is {n.mode!r}, expected 'idle' - not starting")

    def spin_for(sec):
        t1 = time.time() + sec
        while time.time() < t1:
            rclpy.spin_once(n, timeout_sec=0.005)

    spin_for(2.0)
    for what, dur in SEQUENCE:
        events.append([time.time(), what])
        if what in ("stand", "sit"):   # async: keep recording while the service runs
            n.cli[what].wait_for_service(timeout_sec=2.0)
            n.cli[what].call_async(Trigger.Request())
        else:
            n.pub_emote.publish(String(data=what))
        spin_for(dur)
    spin_for(2.0)
    path = Path(out).expanduser().with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, act=np.array(rows), cmd=np.array(cmds) if cmds else np.zeros((0, 13)),
             events=np.array(events, dtype=object))
    print(f"{path}: {len(rows)} control cycles, {len(cmds)} commands")
    print(json.dumps(stats(str(path)), indent=1))


# streams of a recording: name -> columns (all start with the receive time, unix s)
STREAMS = {
    "act": None,                                    # time, then servo_bridge/actuator (docstring there)
    "cmd": 13,                                      # time, joint_commands (12 targets of the policy)
    "cmd_vel": 4,                                   # time, vx, vy (m/s), wz (rad/s)
    "imu": 11,                                      # time, qx qy qz qw, gyro x y z (rad/s), acc x y z (m/s^2)
}
FLUSH_S = 30.0


def record(out: str, seconds: float) -> None:
    """Records actuator, joint_commands, cmd_vel, imu/data and the changes of mode, policy and PWM
    gains; commands nothing (someone else drives the robot, e.g. walking from the web app).

    Every FLUSH_S s the new rows go to <out>.parts/NNNN.npz (memory stays small, a kill -9 loses at
    most FLUSH_S s: merge() puts the parts together later); at the end they are merged into <out>.npz
    and the parts are removed."""
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64MultiArray, String

    buf = {k: [] for k in STREAMS}
    events = []
    rclpy.init()
    n = rclpy.create_node("actuator_record")
    n.create_subscription(Float64MultiArray, "servo_bridge/actuator",
                          lambda m: buf["act"].append([time.time(), *m.data]), 200)
    # the policy node names its joints per message, and not always in the same order (stand: config
    # order, walk: the policy's order, grouped by type): stored in JOINTS order
    cmd_names, order = list(JOINTS), {}

    def cmd(m):
        key = tuple(m.name)
        if key not in order:
            order[key] = [key.index(j) for j in JOINTS] if set(JOINTS) <= set(key) else None
        idx = order[key]
        if idx is not None:
            buf["cmd"].append([time.time(), *(m.position[i] for i in idx)])

    n.create_subscription(JointState, "joint_commands", cmd, qos_profile_sensor_data)
    n.create_subscription(Twist, "cmd_vel",
                          lambda m: buf["cmd_vel"].append([time.time(), m.linear.x, m.linear.y, m.angular.z]), 10)

    def imu(m):
        o, g, a = m.orientation, m.angular_velocity, m.linear_acceleration
        buf["imu"].append([time.time(), o.x, o.y, o.z, o.w, g.x, g.y, g.z, a.x, a.y, a.z])

    n.create_subscription(Imu, "imu/data", imu, qos_profile_sensor_data)
    last = {}

    def change(key, text):   # mode and policy come at 50 Hz: keep only the changes
        if last.get(key) != text:
            last[key] = text
            events.append([time.time(), text])

    n.create_subscription(String, "policy_node/mode", lambda m: change("mode", m.data), 10)
    # what was being tested: gains (servo bridge, latched), policy in use, velocity commands
    n.create_subscription(String, "policy_node/policy", lambda m: change("policy", "policy " + m.data), 10)
    n.create_subscription(Float64MultiArray, "servo_bridge/pwm_gains",
                          lambda m: change("gains", "gains kp {:g} kd {:g} backemf {:g}".format(*m.data)),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    n.create_subscription(String, "policy_node/deploy", lambda m: change("deploy", "deploy " + m.data),
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    path = Path(out).expanduser().with_suffix(".npz")
    parts = path.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    counts = {k: 0 for k in STREAMS}
    n_part = 0

    def flush():
        nonlocal n_part
        chunk = {k: np.array(v, dtype=np.float64) for k, v in buf.items() if v}
        for k in buf:
            counts[k] += len(buf[k])
            buf[k] = []
        tmp = parts / f"{n_part:04d}.tmp.npz"
        np.savez(tmp, events=np.array(events, dtype=object), cmd_names=np.array(cmd_names, dtype=str),
                 **chunk)   # events, cmd_names: all so far, the last part wins
        tmp.rename(parts / f"{n_part:04d}.npz")
        n_part += 1

    # Ctrl-C / SIGINT / SIGTERM end the recording and keep the data: rclpy turns SIGINT into an
    # ExternalShutdownException, not a KeyboardInterrupt (lost a walk test that way, 2026-11-07)
    t1, t_flush = time.time() + seconds, time.time() + FLUSH_S
    try:
        while time.time() < t1:
            rclpy.spin_once(n, timeout_sec=0.005)
            if time.time() > t_flush:
                flush()
                t_flush = time.time() + FLUSH_S
    except (KeyboardInterrupt, Exception) as e:   # noqa: BLE001 - whatever ends it, keep the data
        print(f"recording ended: {type(e).__name__}")
    finally:
        flush()
        merge(parts, path)
    print(f"{path}: {counts['act']} control cycles, {counts['cmd']} commands, {counts['imu']} imu, "
          f"events {[e[1] for e in events]}")


def merge(parts: str | Path, path: str | Path | None = None) -> Path:
    """<x>.parts/NNNN.npz -> <x>.npz (also for the parts a killed recorder left), removes the parts."""
    parts = Path(parts)
    path = Path(path) if path else parts.with_suffix(".npz")
    files = sorted(f for f in parts.glob("[0-9][0-9][0-9][0-9].npz"))
    got = {k: [] for k in STREAMS}
    events = np.zeros((0, 2), dtype=object)
    cmd_names = np.array([], dtype=str)
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            for k in STREAMS:
                if k in d and len(d[k]):
                    got[k].append(d[k])
            events = d["events"]
            cmd_names = d["cmd_names"] if "cmd_names" in d else cmd_names
    out = {k: np.concatenate(v) if v else np.zeros((0, STREAMS[k] or 3)) for k, v in got.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, events=events, joints=np.array(JOINTS), cmd_names=cmd_names, **out)
    tmp.rename(path)
    for f in parts.iterdir():
        f.unlink()
    parts.rmdir()
    return path


# ------------------------------------------------------------------------------- analysis
def load(path: str):
    if Path(path).is_dir():   # the parts of a recording that did not end cleanly
        path = str(merge(path))
    d = np.load(path, allow_pickle=True)
    a = d["act"]
    t = a[:, 1]
    blk = a[:, 3:3 + 5 * 12].reshape(len(a), 12, 5)
    return t, blk[:, :, 0], blk[:, :, 1], blk[:, :, 2], blk[:, :, 3], blk[:, :, 4]


def stats(path: str) -> dict:
    t, qt, q, qd, duty, cur = load(path)
    dt = np.diff(t) * 1e3
    on = np.any(np.abs(duty) > 1e-9, axis=1)
    k = 16  # ~0.1 s at 160-250 Hz
    vt = np.zeros_like(qt)
    vt[k:-k] = (qt[2 * k:] - qt[:-2 * k]) / (t[2 * k:] - t[:-2 * k])[:, None]
    out = {"loop": {"hz": round(len(t) / (t[-1] - t[0]), 1), "dt_p50_ms": round(float(np.median(dt)), 2),
                    "dt_p95_ms": round(float(np.percentile(dt, 95)), 2), "dt_max_ms": round(float(dt.max()), 1)},
           "joints": {}}
    for j, name in enumerate(JOINTS):
        moving = on & (np.abs(vt[:, j]) > 0.15)
        hold = on & (np.abs(vt[:, j]) < 0.02)
        r = {}
        if moving.sum() > 30:
            stuck = moving & (np.abs(qd[:, j]) < 1e-6)
            runs = np.diff(np.r_[0, stuck.astype(int), 0])
            r["motion_stuck_pct"] = round(100 * stuck.sum() / moving.sum(), 1)
            r["motion_stick_phases"] = int((runs == 1).sum())
            r["motion_lag_deg"] = round(float(np.degrees(np.abs(qt[moving, j] - q[moving, j])).mean()), 2)
        if hold.sum() > 50:
            qh = q[:, j]
            hp = qh - np.convolve(qh, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
            dh = duty[:, j] - np.convolve(duty[:, j], np.ones(9) / 9, mode="same")
            r["hold_wobble_deg"] = round(float(np.degrees(hp[hold][k:-k].std())), 3)
            r["hold_duty_chatter"] = round(float(dh[hold][k:-k].std()), 4)
            r["hold_err_deg"] = round(float(np.degrees(np.abs(qt[hold, j] - q[hold, j])).mean()), 2)
        out["joints"][name] = r
    by_type = {}
    for typ in ("HAA", "HFE", "KFE"):
        rs = [v for n_, v in out["joints"].items() if n_.endswith(typ)]
        by_type[typ] = {key: round(float(np.mean([r[key] for r in rs if key in r])), 3)
                        for key in ("motion_stuck_pct", "motion_lag_deg", "hold_wobble_deg", "hold_duty_chatter",
                                    "hold_err_deg") if any(key in r for r in rs)}
    out["by_type"] = by_type
    return out


def compare(a: str, b: str) -> None:
    sa, sb = stats(a), stats(b)
    print(f"{'':22s} {'before':>10s} {'after':>10s}")
    for key in ("hz", "dt_p95_ms", "dt_max_ms"):
        print(f"loop {key:17s} {sa['loop'][key]:10} {sb['loop'][key]:10}")
    for typ in ("HAA", "HFE", "KFE"):
        for key in sorted(set(sa["by_type"][typ]) | set(sb["by_type"][typ])):
            print(f"{typ} {key:18s} {sa['by_type'][typ].get(key, '-'):>10} {sb['by_type'][typ].get(key, '-'):>10}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("--out", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--seconds", type=float, default=300.0)
    sub.add_parser("stats").add_argument("npz")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args.out)
    elif args.cmd == "record":
        record(args.out, args.seconds)
    elif args.cmd == "stats":
        print(json.dumps(stats(args.npz), indent=1))
    else:
        compare(args.before, args.after)


if __name__ == "__main__":
    main()
