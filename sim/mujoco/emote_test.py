"""Play emotes in MuJoCo before trying them on the robot.

    python sim/mujoco/emote_test.py                       # all emotes, report
    python sim/mujoco/emote_test.py wave --view
    python sim/mujoco/emote_test.py --robust              # + heavier / softer / slippery robots
    python sim/mujoco/emote_test.py pee --video out/      # out/pee.mp4 + out/pee.png (contact sheet)

Starts from the stand keyframe and drives the position actuators through the
emote keyframes exactly like the robot's controller (cosine ramps, holds, back
to the stand pose). Reports the largest body tilt, the smallest support margin
(distance of the centre of mass, projected on the floor, to the edge of the
polygon of the ground contacts; negative = outside, the robot only stays up
by moving; measured once the ground contacts settled for 0.1 s), the
clearance (closest distance of a body other than the feet to the floor), how
far a standing foot slid, whether anything but the feet touched the ground
and the peak torque. Exit code 1 if an emote tips the robot over (tilt > 45 deg)
or something other than the feet (and the bodies the emote lists in
``allow_contact``) touches the ground.

``--robust`` plays every emote again on perturbed models (CoM shifted, more
mass on the base, softer servos, less floor friction) and fails it if one of
them tips over or slides a foot by more than 3 cm; the real robot is not the
nominal model.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from mcdog.config import load_config
from mcdog.controller import _Ramp
from mcdog.emotes import EmoteLibrary

SCENE = Path(__file__).resolve().parent / "scene.xml"
FEET = ("LF", "RF", "LH", "RH")

# (name, change): perturbed models for --robust. CoM shifts move the base's centre of mass
# (x forward, y left), "mass" adds a payload at the base's CoM, "kp" scales the servo stiffness,
# "friction" the floor friction.
VARIANTS = [
    ("nominal", {}),
    ("com +x 1.5 cm", {"com": (0.015, 0.0)}),
    ("com -x 1.5 cm", {"com": (-0.015, 0.0)}),
    ("com +y 1 cm", {"com": (0.0, 0.01)}),
    ("com -y 1 cm", {"com": (0.0, -0.01)}),
    ("+0.3 kg", {"mass": 0.3}),
    ("+0.3 kg, com +x 1 cm", {"mass": 0.3, "com": (0.01, 0.0)}),
    ("kp x0.8", {"kp": 0.8}),
    ("kp x0.8, com +x 1 cm", {"kp": 0.8, "com": (0.01, 0.0)}),
    ("friction 0.5", {"friction": 0.5}),
]


def perturb(m: mujoco.MjModel, change: dict) -> None:
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if "mass" in change:
        s = (m.body_mass[base] + change["mass"]) / m.body_mass[base]
        m.body_mass[base] *= s
        m.body_inertia[base] *= s
    if "com" in change:
        m.body_ipos[base, :2] += change["com"]
    if "kp" in change:
        m.actuator_gainprm[:, 0] *= change["kp"]
        m.actuator_biasprm[:, 1] *= change["kp"]
    if "friction" in change:
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        m.geom_friction[floor, 0] *= change["friction"]


def convex_hull(pts: list[np.ndarray]) -> list[np.ndarray]:
    """Counter-clockwise convex hull (monotone chain)."""
    pts = sorted({(round(float(p[0]), 5), round(float(p[1]), 5)) for p in pts})
    if len(pts) < 3:
        return [np.array(p) for p in pts]

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return [np.array(p) for p in half(pts) + half(pts[::-1])]


def support_margin(com_xy: np.ndarray, pts: list[np.ndarray]) -> float:
    """Signed distance (m) of com_xy to the edge of the convex hull of the contact points
    (> 0 inside)."""
    pts = convex_hull(pts)
    if len(pts) < 3:
        return -math.inf
    best = math.inf
    for i, a in enumerate(pts):
        t = pts[(i + 1) % len(pts)] - a
        n = np.array([-t[1], t[0]]) / max(1e-9, float(np.linalg.norm(t)))        # inward normal
        best = min(best, float(n @ (com_xy - a)))
    return best


class Recorder:
    """Offscreen frames of a run, one camera per azimuth side by side: an mp4 (needs ffmpeg) and a
    contact sheet png. Azimuth in deg: 0 looks along +x (from behind), 90 from the right side,
    180 from the front, 270 from the left side."""

    def __init__(self, m, path: Path, azimuths=(215.0, 325.0), fps: int = 30, size=(480, 360), sheet: int = 12):
        self.m, self.path, self.fps, self.sheet = m, path, fps, sheet
        self.renderer = mujoco.Renderer(m, size[1], size[0])
        self.cams = []
        for az in azimuths:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.distance, cam.azimuth, cam.elevation = 0.7, float(az), -15.0
            self.cams.append(cam)
        self.frames: list[np.ndarray] = []
        self.next_t = 0.0

    def __call__(self, d, t: float) -> None:
        if t + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        views = []
        for cam in self.cams:
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.08]
            self.renderer.update_scene(d, cam)
            views.append(self.renderer.render().copy())
        self.frames.append(np.concatenate(views, axis=1))

    def close(self, title: str = "") -> None:
        from PIL import Image, ImageDraw

        self.path.parent.mkdir(parents=True, exist_ok=True)
        h, w, _ = self.frames[0].shape
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "20", str(self.path.with_suffix(".mp4"))],
                              stdin=subprocess.PIPE)
        for f in self.frames:
            ff.stdin.write(f.tobytes())
        ff.stdin.close()
        ff.wait()
        idx = np.linspace(0, len(self.frames) - 1, self.sheet).round().astype(int)
        cols = 3
        rows = math.ceil(len(idx) / cols)
        sw, sh = w // 2, h // 2
        sheet = Image.new("RGB", (cols * sw, rows * sh + 24), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 5), title, fill="black")
        for k, i in enumerate(idx):
            im = Image.fromarray(self.frames[i]).resize((sw, sh))
            sheet.paste(im, ((k % cols) * sw, 24 + (k // cols) * sh))
            draw.text(((k % cols) * sw + 4, 24 + (k // cols) * sh + 4), f"t={i / self.fps:.1f}s", fill="white")
        sheet.save(self.path.with_suffix(".png"))
        self.renderer.close()


def run_emote(m, d, cfg, emote, viewer=None, recorder=None, trace=None) -> dict:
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
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_foot"): leg for leg in FEET}
    stall = float(m.actuator_forcerange[0, 1])
    allowed = set(emote.allow_contact)
    # collision geoms whose distance to the floor counts as clearance (not feet, not allowed bodies)
    others = [g for g in range(m.ngeom) if g != floor and m.geom_contype[g] | m.geom_conaffinity[g]
              and int(m.geom_bodyid[g]) not in feet
              and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) not in allowed
              and int(m.geom_bodyid[g]) != 0]
    fromto = np.zeros(6)
    max_tilt, peak, touched, min_margin, max_slip, clearance = 0.0, 0.0, set(), math.inf, 0.0, math.inf
    step, lowest = 0, ""
    slid: dict[int, np.ndarray] = {}               # how far (xy) a planted foot slid since touchdown
    jacp = np.zeros((3, m.nv))
    contact_set, contact_since = frozenset(), 0.0
    t, done = 0.0, False
    while not done or t < sum(times) + 1.0:
        targets, done = ramp(t)
        d.ctrl[:] = [targets[n] for n in names]
        mujoco.mj_step(m, d)
        t += m.opt.timestep
        up = d.xmat[base].reshape(3, 3)[:, 2]
        max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, up[2])))))
        peak = max(peak, float(np.abs(d.actuator_force).max()))
        down, support = {}, []
        for c in d.contact[: d.ncon]:
            if floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == floor else c.geom1
                b = int(m.geom_bodyid[other])
                support.append(c.pos[:2].copy())
                if b in feet:
                    down[b] = c.pos.copy()
                else:
                    touched.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b))
        for b in list(slid):
            if b not in down:
                del slid[b]
        for b, pos in down.items():       # slip = velocity of the foot's material point at the contact
            mujoco.mj_jac(m, d, jacp, None, pos, b)
            slid[b] = slid.get(b, np.zeros(2)) + (jacp @ d.qvel)[:2] * m.opt.timestep
            max_slip = max(max_slip, float(np.linalg.norm(slid[b])))
        # the support margin only once the set of ground contacts has settled for 0.1 s: a foot
        # setting down rocks the robot for a moment, which is no sign of tipping over
        now = frozenset(down)
        if now != contact_set:
            contact_set, contact_since = now, t
        if len(support) >= 3 and t - contact_since >= 0.1:
            margin = support_margin(d.subtree_com[base, :2], support)
            min_margin = min(min_margin, margin)
            if trace is not None:
                trace.append((t, margin, sorted(feet[b] for b in down)))
        step += 1
        if step % 10 == 0:
            for g in others:
                dist = mujoco.mj_geomDistance(m, d, floor, g, 0.1, fromto)
                if dist < clearance:
                    clearance, lowest = dist, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
        if viewer is not None:
            viewer.sync()
            time.sleep(m.opt.timestep)
        if recorder is not None:
            recorder(d, t)
    return {"max_tilt": max_tilt, "peak_torque": peak / stall, "touched": sorted(touched),
            "end_height": float(d.qpos[2]), "min_margin": min_margin, "max_slip": max_slip,
            "clearance": clearance, "lowest": lowest}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="emotes (default: all)")
    ap.add_argument("--scene", type=Path, default=SCENE)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--robust", action="store_true", help="also play them on perturbed models")
    ap.add_argument("--video", type=Path, default=None, metavar="DIR",
                    help="write DIR/<emote>.mp4 and a contact sheet DIR/<emote>.png (nominal model)")
    ap.add_argument("--azimuth", default="215,325",
                    help="camera azimuths for --video (deg, 180 = from the front, 270 = from the left)")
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
        rec = Recorder(m, a.video / name, [float(v) for v in a.azimuth.split(",")]) if a.video else None
        r = run_emote(m, d, cfg, e, viewer, rec)
        unexpected = [b for b in r["touched"] if b not in e.allow_contact]
        bad = r["max_tilt"] > 45 or bool(unexpected)
        ok &= not bad
        print(f"{name:12s} max tilt {r['max_tilt']:5.1f} deg  margin {r['min_margin'] * 100:5.1f} cm  "
              f"clearance {r['clearance'] * 100:4.1f} cm ({r['lowest']})  "
              f"peak torque {r['peak_torque']*100:3.0f} % stall  "
              f"ground contact {', '.join(r['touched']) or 'feet only'}"
              f"{' (allowed)' if r['touched'] and not unexpected else ''}  {'FAIL' if bad else 'ok'}")
        if rec is not None:
            rec.close(f"{name}: max tilt {r['max_tilt']:.1f} deg, margin {r['min_margin'] * 100:.1f} cm")
        if a.robust:
            worst = None
            for vname, change in VARIANTS[1:]:
                mv = mujoco.MjModel.from_xml_path(str(a.scene))
                perturb(mv, change)
                rv = run_emote(mv, mujoco.MjData(mv), cfg, e)
                fell = rv["max_tilt"] > 45 or rv["end_height"] < 0.08 or rv["max_slip"] > 0.03
                ok &= not fell
                if worst is None or rv["min_margin"] < worst[1]["min_margin"]:
                    worst = (vname, rv)
                if fell:
                    print(f"{'':12s}   {vname:22s} tilt {rv['max_tilt']:5.1f} deg  slip {rv['max_slip'] * 100:.1f} cm"
                          f"  FAIL")
            print(f"{'':12s}   worst of {len(VARIANTS) - 1} variants: {worst[0]}, margin "
                  f"{worst[1]['min_margin'] * 100:.1f} cm, tilt {worst[1]['max_tilt']:.1f} deg")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
