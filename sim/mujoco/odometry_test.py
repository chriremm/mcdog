#!/usr/bin/env python3
"""Leg odometry (mcdog.odometry) against MuJoCo's ground truth, on the kinematic crawl gait.

    .venv/bin/python sim/mujoco/odometry_test.py                  # 4 cycles, prints estimate vs truth
    .venv/bin/python sim/mujoco/odometry_test.py --cycles 8 --step 0.04

The joints are read like on the robot: 100 Hz, quantised to the servo encoder (4096 ticks / turn),
the orientation like the IMU (base quaternion). The feet really slip and the body really sways
here, so the error is a first idea of what the calibration factors have to correct; the real
robot walks with the RL policy (a trot), docs/odometry.md.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from mcdog.config import load_config
from mcdog.dynamics import load_model
from mcdog.dynamics.gait import CrawlParams, goal_offsets, plan_crawl, sample
from mcdog.dynamics.mjsim import TorqueSim
from mcdog.dynamics.rotations import quat_to_rotmat
from mcdog.odometry import LegOdometry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--step", type=float, default=0.03, help="step length per cycle, m")
    ap.add_argument("--rate", type=float, default=100.0, help="joint_states rate, Hz")
    ap.add_argument("--no-quantise", action="store_true", help="exact joint angles instead of encoder ticks")
    args = ap.parse_args()

    model = load_model()
    cfg = load_config()
    traj = plan_crawl(model, args.cycles, CrawlParams(step_length=args.step))
    offset = goal_offsets(model, traj, float(cfg.raw["actuator"]["stiffness"]))
    sim = TorqueSim(model, rate=50.0, torque_actuators=False)
    sim.set_state(model.q_from_joints(traj.q_j[0], traj.I_r_IB[0]))
    sim.d.ctrl[sim.act_idx] = traj.q_j[0]
    every = max(1, int(round(1.0 / (args.rate * sim.m.opt.timestep))))
    log = sim.run(lambda t, q, u: sample(traj, t, offset), traj.t[-1] + 1.0, log_every=every)

    tick = 2 * math.pi / float(cfg.raw["servo"]["ticks_per_rev"])
    odo = LegOdometry.from_config(cfg.raw, model=model)
    q0 = log["q"][0]
    for t, q in zip(log["t"], log["q"]):
        qj = q[7:] if args.no_quantise else np.round(q[7:] / tick) * tick
        odo.update(float(t), dict(zip(model.joint_names, qj)), quat_to_rotmat(q[3:7]), active=True)
    truth = log["q"][-1, :2] - q0[:2]
    yaw = lambda q: math.atan2(*(quat_to_rotmat(q[3:7])[[1, 0], 0]))  # noqa: E731
    dyaw = math.degrees(yaw(log["q"][-1]) - yaw(q0))
    est = np.array([odo.x, odo.y])
    print(f"truth     x {truth[0]:+.4f} m  y {truth[1]:+.4f} m  yaw {dyaw:+.2f} deg")
    print(f"odometry  x {est[0]:+.4f} m  y {est[1]:+.4f} m  yaw {math.degrees(odo.yaw):+.2f} deg "
          f"(feet alone {math.degrees(odo.legs_yaw):+.2f} deg)")
    if abs(truth[0]) > 1e-3:
        print(f"forward factor that would correct it: {truth[0] / est[0]:.3f}  "
              f"(error {100 * (est[0] - truth[0]) / truth[0]:+.1f} %)")


if __name__ == "__main__":
    main()
