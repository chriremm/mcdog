#!/usr/bin/env python3
"""Kinematic crawl gait (mcdog.dynamics.gait) in MuJoCo, simulation only.

    .venv/bin/python sim/mujoco/crawl_demo.py                    # 2 cycles headless, prints the result
    .venv/bin/python sim/mujoco/crawl_demo.py --viewer           # watch it (real time)
    .venv/bin/python sim/mujoco/crawl_demo.py --delay 0.05       # position-mode-like command delay
    .venv/bin/python sim/mujoco/crawl_demo.py --save crawl.npz   # joint trajectory for later use

The robot runs with the MJCF's position actuators (the PWM-mode actuator of config/robot.yaml:
kp, damping, armature, joint friction). ``--no-offset`` turns off the gravity goal offset
``q* + g_hat / kp`` (docs/kinematics-dynamics.md#7-crawl-gait).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from mcdog.config import load_config
from mcdog.dynamics import load_model
from mcdog.dynamics.gait import CrawlParams, goal_offsets, plan_crawl, sample
from mcdog.dynamics.mjsim import TorqueSim
from mcdog.dynamics.rotations import quat_to_rotmat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--step", type=float, default=0.03, help="step length per cycle, m")
    ap.add_argument("--height", type=float, default=None, help="swing height, m (default: step / 2)")
    ap.add_argument("--margin", type=float, default=0.02, help="CoM margin in the support triangle, m")
    ap.add_argument("--t-shift", type=float, default=1.5)
    ap.add_argument("--t-swing", type=float, default=1.0)
    ap.add_argument("--t-body", type=float, default=1.5)
    ap.add_argument("--no-offset", action="store_true", help="no gravity goal offset g_hat / kp")
    ap.add_argument("--delay", type=float, default=0.0, help="command delay, s")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--save", default=None, help="write the planned trajectory to this .npz")
    args = ap.parse_args()

    model = load_model()
    params = CrawlParams(step_length=args.step, step_height=args.height, margin=args.margin,
                         t_shift=args.t_shift, t_swing=args.t_swing, t_body=args.t_body)
    traj = plan_crawl(model, args.cycles, params)
    kp = float(load_config().raw["actuator"]["stiffness"])
    offset = None if args.no_offset else goal_offsets(model, traj, kp)
    air = ~traj.contact.all(axis=1)
    print(f"planned: {len(traj.t)} samples, {traj.t[-1]:.1f} s, base +{traj.I_r_IB[-1, 0] - traj.I_r_IB[0, 0]:.3f} m, "
          f"min CoM margin on 3 feet {traj.margin()[air].min() * 1000:.1f} mm")
    if args.save:
        np.savez(args.save, t=traj.t, q_j=traj.q_j, q_offset=offset if offset is not None else 0 * traj.q_j,
                 I_r_IB=traj.I_r_IB, feet=traj.feet, contact=traj.contact, joint_names=model.joint_names)
        print(f"saved {args.save}")

    sim = TorqueSim(model, rate=params.rate, delay=args.delay, torque_actuators=False)
    sim.set_state(model.q_from_joints(traj.q_j[0], traj.I_r_IB[0]))
    sim.d.ctrl[sim.act_idx] = traj.q_j[0]
    duration = traj.t[-1] + 1.0
    if args.viewer:
        import mujoco
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.m, sim.d) as viewer:
            t_wall = time.monotonic()
            while viewer.is_running() and sim.time < duration:
                sim.d.ctrl[sim.act_idx] = sample(traj, sim.time - args.delay, offset)
                mujoco.mj_step(sim.m, sim.d)
                viewer.sync()
                ahead = sim.time - (time.monotonic() - t_wall)
                if ahead > 0:
                    time.sleep(ahead)
        q = sim.state()[0]
        print(f"base moved {q[0] - traj.I_r_IB[0, 0]:+.3f} m")
        return
    log = sim.run(lambda t, q, u: sample(traj, t, offset), duration, log_every=25)
    qb = log["q"]
    tilt = max(np.degrees(np.arccos(np.clip(quat_to_rotmat(x[3:7])[2, 2], -1, 1))) for x in qb)
    print(f"MuJoCo: base moved x {qb[-1, 0] - qb[0, 0]:+.3f} m, y {qb[-1, 1] - qb[0, 1]:+.3f} m, "
          f"lowest base {qb[:, 2].min():.3f} m, max tilt {tilt:.1f} deg")


if __name__ == "__main__":
    main()
