"""Play emotes in MuJoCo before trying them on the robot.

    python sim/mujoco/emote_test.py             # all emotes, report
    python sim/mujoco/emote_test.py wave --view

Starts from the stand keyframe and drives the position actuators through the
emote keyframes exactly like the robot's controller (cosine ramps, holds, back
to the stand pose). Reports the largest body tilt, whether anything but the
feet touched the ground and the peak torque. Exit code 1 if an emote tips the
robot over (tilt > 45 deg) or something other than the feet (and the bodies the
emote lists in ``allow_contact``) touches the ground.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from mcdog.config import load_config
from mcdog.controller import _Ramp
from mcdog.emotes import EmoteLibrary

SCENE = Path(__file__).resolve().parent / "scene.xml"


def run_emote(m, d, cfg, emote, viewer=None) -> dict:
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    mujoco.mj_resetDataKeyframe(m, d, key)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    stand = cfg.pose("stand")
    for _ in range(int(1.0 / m.opt.timestep)):  # settle
        mujoco.mj_step(m, d)
    points, times = [], []
    for pose, f in zip(emote.poses(cfg), emote.keyframes):
        points.append(pose)
        times.append(f.duration)
        if f.hold:
            points.append(pose)
            times.append(f.hold)
    points.append(stand)
    times.append(0.8)
    ramp = _Ramp(stand, points, times, 0.0)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    stall = float(m.actuator_forcerange[0, 1])
    max_tilt, peak, touched = 0.0, 0.0, set()
    t, done = 0.0, False
    while not done or t < sum(times) + 1.0:
        targets, done = ramp(t)
        d.ctrl[:] = [targets[n] for n in names]
        mujoco.mj_step(m, d)
        t += m.opt.timestep
        up = d.xmat[base].reshape(3, 3)[:, 2]
        max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, up[2])))))
        peak = max(peak, float(np.abs(d.actuator_force).max()))
        for c in d.contact[: d.ncon]:
            if floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == floor else c.geom1
                body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other])
                if not body.endswith("_foot"):
                    touched.add(body)
        if viewer is not None:
            viewer.sync()
            time.sleep(m.opt.timestep)
    return {"max_tilt": max_tilt, "peak_torque": peak / stall, "touched": sorted(touched),
            "end_height": float(d.qpos[2])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="emotes (default: all)")
    ap.add_argument("--scene", type=Path, default=SCENE)
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    lib = EmoteLibrary(cfg)
    m = mujoco.MjModel.from_xml_path(str(a.scene))
    d = mujoco.MjData(m)
    viewer = None
    if a.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(m, d)
    ok = True
    for name in a.names or lib.names():
        e = lib.get(name)
        e.validate(cfg)
        r = run_emote(m, d, cfg, e, viewer)
        unexpected = [b for b in r["touched"] if b not in e.allow_contact]
        bad = r["max_tilt"] > 45 or bool(unexpected)
        ok &= not bad
        print(f"{name:12s} max tilt {r['max_tilt']:5.1f} deg  peak torque {r['peak_torque']*100:3.0f} % stall  "
              f"ground contact {', '.join(r['touched']) or 'feet only'}"
              f"{' (allowed)' if r['touched'] and not unexpected else ''}  {'FAIL' if bad else 'ok'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
