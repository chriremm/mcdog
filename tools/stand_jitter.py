#!/usr/bin/env python3
"""Jitter while the robot stands or walks with the policy (mcdog service RUNNING, ROS sourced).

    python3 tools/stand_jitter.py --label "P32 D32 stand" --secs 30

Records /joint_states for --secs and prints per joint and overall: velocity rms after removing
the slow motion (0.5 s moving average), direction reversals per second (|qd| > 0.3 rad/s on both
sides, the same measure as the simulation gait test) and the effort (load) std. One summary row
is appended to tools/stand_jitter.csv, the raw data to tools/gain_test_traces/jitter_<label>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--secs", type=float, default=30.0)
    args = ap.parse_args()
    rclpy.init()
    node = Node("stand_jitter")
    t, q, qd, eff, names = [], [], [], [], []

    def cb(m: JointState):
        if not names:
            names.extend(m.name)
        t.append(time.monotonic()), q.append(list(m.position)), qd.append(list(m.velocity)), eff.append(list(m.effort))

    node.create_subscription(JointState, "joint_states", cb, qos_profile_sensor_data)
    t_end = time.monotonic() + args.secs
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()
    if len(t) < 20:
        raise SystemExit("no /joint_states - is the mcdog service running?")
    t, q, qd, eff = (np.array(a, float) for a in (t, q, qd, eff))
    rate = (len(t) - 1) / (t[-1] - t[0])
    k = max(1, int(0.5 * rate))
    kern = np.ones(k) / k
    vel = np.gradient(q, t, axis=0)
    fast = vel - np.stack([np.convolve(vel[:, i], kern, mode="same") for i in range(vel.shape[1])], 1)
    vrms = np.sqrt(np.mean(fast[k:-k] ** 2, axis=0))
    rev = ((np.sign(qd[1:]) != np.sign(qd[:-1])) & (np.abs(qd[1:]) > 0.3) & (np.abs(qd[:-1]) > 0.3)).sum(0)
    rev_s = rev / (t[-1] - t[0])
    estd = eff.std(0) if eff.size else np.zeros(len(names))
    print(f"{args.label}: {len(t)} samples at {rate:.0f} Hz")
    print(f"{'joint':8} {'vel_rms':>8} {'rev/s':>6} {'eff_std':>8}")
    for i, n in enumerate(names):
        print(f"{n:8} {vrms[i]:8.3f} {rev_s[i]:6.2f} {estd[i]:8.3f}")
    row = dict(time=time.strftime("%H:%M:%S"), label=args.label, secs=round(t[-1] - t[0], 1), hz=round(rate),
               vel_rms=round(float(vrms.mean()), 4), rev_per_s=round(float(rev_s.mean()), 3),
               eff_std=round(float(estd.mean()), 4), worst_joint=names[int(vrms.argmax())])
    print("overall:", row)
    out = HERE / "stand_jitter.csv"
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    (HERE / "gain_test_traces").mkdir(exist_ok=True)
    (HERE / "gain_test_traces" / f"jitter_{args.label.replace(' ', '_')}.json").write_text(json.dumps(
        dict(label=args.label, names=names, t=(t - t[0]).round(4).tolist(), q=q.round(5).tolist(),
             qd=qd.round(4).tolist(), effort=eff.round(4).tolist())))


if __name__ == "__main__":
    main()
