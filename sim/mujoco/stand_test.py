"""MuJoCo smoke test of the robot model: does it stand?

    python sim/mujoco/stand_test.py            # 4 s holding the stand pose, prints a report
    python sim/mujoco/stand_test.py --view     # same, with the viewer

Starts from the "stand" keyframe, keeps the position actuators at the stand
pose and checks: the base stays up and level, only the feet touch the ground,
no self-collisions, joint torques well below the servo stall torque.
Exit code 1 if a check fails. Run it after every model import.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent / "scene.xml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=SCENE)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args(argv)

    m = mujoco.MjModel.from_xml_path(str(a.scene))
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    mujoco.mj_resetDataKeyframe(m, d, key)
    stall = float(m.actuator_forcerange[0, 1])
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    print(f"model: {m.nbody} bodies, {m.nu} actuators, mass {m.body_subtreemass[base]:.3f} kg, "
          f"start height {d.qpos[2]:.3f} m")

    viewer = None
    if a.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(m, d)
    steps = int(a.seconds / m.opt.timestep)
    heights, peak = [], np.zeros(m.nu)
    for i in range(steps):
        mujoco.mj_step(m, d)
        heights.append(d.qpos[2])
        if i > steps // 2:
            peak = np.maximum(peak, np.abs(d.actuator_force))
        if viewer is not None:
            viewer.sync()
            time.sleep(m.opt.timestep)

    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    ground, self_contacts = set(), set()
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1, n2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in (b1, b2))
        if floor in (c.geom1, c.geom2):
            ground.add(n2 if c.geom1 == floor else n1)
        else:
            self_contacts.add(tuple(sorted((n1, n2))))
    up = d.xmat[base].reshape(3, 3)[:, 2]
    tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
    h_end, drift = heights[-1], np.ptp(heights[-int(1 / m.opt.timestep):])

    print(f"base height: {h_end:.3f} m (drift in the last second {drift*1e3:.2f} mm), tilt {tilt:.1f} deg")
    print(f"ground contacts: {sorted(ground)}")
    print(f"self contacts:   {sorted(self_contacts) or 'none'}")
    for kind in ("HAA", "HFE", "KFE"):
        v = [peak[i] for i, n in enumerate(names) if n.endswith(kind)]
        print(f"{kind}: peak |tau| {max(v):.3f} Nm = {max(v)/stall*100:.0f} % of stall")

    ok = True
    if not ground or any(not g.endswith("_foot") for g in ground):
        print("FAIL: something other than the feet touches the ground")
        ok = False
    if h_end < 0.5 * heights[0] or tilt > 10:
        print("FAIL: the robot sinks or tips over")
        ok = False
    if self_contacts:
        print("FAIL: self-collision in the stand pose (collision boxes overlap?)")
        ok = False
    if peak.max() > 0.6 * stall:
        print("FAIL: more than 60 % of stall torque needed just to stand")
        ok = False
    print("OK - the model stands" if ok else "model check FAILED")
    if viewer is not None:
        input("Enter to close the viewer")
        viewer.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
