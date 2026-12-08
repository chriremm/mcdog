"""Play the emotes in Isaac Lab with the PWM servo model, before trying them on the robot.

    python sim/isaaclab/scripts/emote_sim.py --headless                          # all emotes, report
    python sim/isaaclab/scripts/emote_sim.py --headless wave pee --video out/   # + out/<emote>.mp4

The MuJoCo check (sim/mujoco/emote_test.py) uses an ideal PD actuator. Here the joints are the
servos in PWM mode as the gait policies are trained with (assets/mcdog.py pwm_actuator_cfg: the
servo bridge's PD + back-EMF compensation, duty limit, motor torque-speed curve, Coulomb
friction, latency). The emote targets are the controller's (mcdog.controller._Ramp: cosine
ramps, holds, back to the stand pose), updated at the 50 Hz control rate.

Every emote runs on the nominal robot and on perturbed ones, one environment each, side by
side: base CoM shifted forward / backward / sideways, +0.3 kg payload, servos at 85 % strength
with more friction and a sagging supply ("worn"). Reports per emote the largest body tilt, the
smallest support margin (CoM projected on the floor to the edge of the polygon of the feet on
the ground, once the contacts settled for 0.1 s), the lowest base height and any body other
than the feet (and the emote's ``allow_contact``) touching the ground. Exit code 1 if a run
tips over (tilt > 45 deg) or touches the ground with something else.

``--video DIR`` renders the nominal run of every emote from a fixed camera (needs cameras,
enabled automatically) to DIR/<emote>.mp4 and a contact sheet DIR/<emote>.png.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("names", nargs="*", help="emotes (default: all)")
parser.add_argument("--video", default=None, metavar="DIR", help="render the nominal runs to DIR/<emote>.mp4")
parser.add_argument("--video_size", default="640x480")
parser.add_argument("--video_eye", default="0.55,0.45,0.25",
                    help="camera position relative to the robot's start (m; x forward, y left)")
parser.add_argument("--nominal_only", action="store_true", help="no perturbed robots")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from mcdog.config import load_config  # noqa: E402
from mcdog.controller import _Ramp  # noqa: E402
from mcdog.emotes import EmoteLibrary  # noqa: E402
from mcdog_lab.assets import MCDOG_CFG, pwm_actuator_cfg  # noqa: E402
from mcdog_lab.assets.mcdog import PHYSICS_DT  # noqa: E402

DECIMATION = 4                     # targets at 50 Hz like the controller on the robot
FEET = ("LF_foot", "RF_foot", "LH_foot", "RH_foot")

# (name, change) - see perturb()
VARIANTS = [
    ("nominal", {}),
    ("com +x 1.5 cm", {"com": (0.015, 0.0)}),
    ("com -x 1.5 cm", {"com": (-0.015, 0.0)}),
    ("com +y 1 cm", {"com": (0.0, 0.01)}),
    ("+0.3 kg, com +x 1 cm", {"mass": 0.3, "com": (0.01, 0.0)}),
    ("worn servos", {"strength": 0.85, "coulomb": 1.5, "sag": 0.1}),
]


@configclass
class EmoteSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=0.8, restitution=0.0)))
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85)))
    robot = MCDOG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", actuators={"legs": pwm_actuator_cfg()})
    contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=1)


def support_margin(com, pts) -> float:
    """Signed distance (m) of com (xy) to the edge of the convex hull of pts (xy), > 0 inside."""
    pts = sorted({(round(float(p[0]), 5), round(float(p[1]), 5)) for p in pts})
    if len(pts) < 3:
        return -math.inf

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    hull = half(pts) + half(pts[::-1])
    best = math.inf
    for i, a in enumerate(hull):
        b = hull[(i + 1) % len(hull)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        n = math.hypot(tx, ty) or 1e-9
        best = min(best, (-ty * (com[0] - a[0]) + tx * (com[1] - a[1])) / n)
    return best


def perturb(robot, env_ids: list[int], change: dict) -> None:
    if not env_ids or not change:
        return
    ids = torch.tensor(env_ids, dtype=torch.int32)
    base = robot.body_names.index("base_link")
    view = robot.root_physx_view
    if "mass" in change:
        masses = view.get_masses()
        inertia = view.get_inertias()
        s = (masses[ids, base] + change["mass"]) / masses[ids, base]
        masses[ids, base] *= s
        inertia[ids, base] *= s[:, None]
        view.set_masses(masses, ids)
        view.set_inertias(inertia, ids)
    if "com" in change:
        coms = view.get_coms()
        coms[ids, base, 0] += change["com"][0]
        coms[ids, base, 1] += change["com"][1]
        view.set_coms(coms, ids)
    act = robot.actuators["legs"]
    dev_ids = ids.to(act._strength.device).long()
    if "strength" in change:
        act._strength[dev_ids] = change["strength"]
    if "coulomb" in change:
        act._fc[dev_ids] *= change["coulomb"]
    if "sag" in change:
        act._sag[dev_ids] = change["sag"]


class Video:
    """A fixed camera looking at one environment's robot, frames via a replicator render product."""

    def __init__(self, origin, size, eye):
        import omni.replicator.core as rep

        self.size = size
        pos = tuple(float(o + e) for o, e in zip(origin, eye))
        look = (float(origin[0]), float(origin[1]), 0.08)
        cam = rep.create.camera(position=pos, look_at=look, focal_length=18.0)
        self.rp = rep.create.render_product(cam, size)
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.annot.attach([self.rp])
        self.frames: list[np.ndarray] = []

    def grab(self):
        data = self.annot.get_data()
        if data is not None and getattr(data, "size", 0):
            self.frames.append(np.asarray(data)[:, :, :3].copy())

    def write(self, path: str, fps: int, title: str):
        import imageio
        from PIL import Image, ImageDraw

        frames = self.frames[3:]                       # the first frames are still black / stale
        if not frames:
            print(f"[mcdog] no frames for {path}")
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        imageio.mimwrite(path + ".mp4", frames, fps=fps, codec="libx264", quality=8,
                         macro_block_size=8, pixelformat="yuv420p")
        idx = np.linspace(0, len(frames) - 1, 12).round().astype(int)
        h, w, _ = frames[0].shape
        sw, sh = w // 2, h // 2
        sheet = Image.new("RGB", (4 * sw, 3 * sh + 24), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 5), title, fill="black")
        for k, i in enumerate(idx):
            sheet.paste(Image.fromarray(frames[i]).resize((sw, sh)), ((k % 4) * sw, 24 + (k // 4) * sh))
            draw.text(((k % 4) * sw + 4, 24 + (k // 4) * sh + 4), f"t={(i + 3) / fps:.1f}s", fill="white")
        sheet.save(path + ".png")


def main() -> int:
    cfg = load_config()
    lib = EmoteLibrary(cfg)
    names = args_cli.names or lib.names()
    emotes = [lib.get(n) for n in names]
    for e in emotes:
        e.validate(cfg)
    variants = VARIANTS[:1] if args_cli.nominal_only else VARIANTS
    runs = [(e, vn, ch) for e in emotes for vn, ch in variants]    # one environment each

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device=args_cli.device))
    scene = InteractiveScene(EmoteSceneCfg(num_envs=len(runs), env_spacing=1.0))
    robot, contacts = scene["robot"], scene["contacts"]
    origins = scene.env_origins.cpu().numpy()
    videos = {}
    if args_cli.video:
        w, h = (int(v) for v in args_cli.video_size.lower().split("x"))
        eye = [float(v) for v in args_cli.video_eye.split(",")]
        videos = {i: Video(origins[i], (w, h), eye) for i, (_, vn, _) in enumerate(runs) if vn == "nominal"}
    print(f"[mcdog] scene with {len(runs)} robots", flush=True)
    sim.reset()
    for vn, ch in variants[1:]:
        perturb(robot, [i for i, r in enumerate(runs) if r[1] == vn], ch)

    jn = robot.joint_names
    stand = cfg.pose("stand")
    stand_t = torch.tensor([[stand[n] for n in jn]], device=sim.device)
    ramps, length = [], 0.0
    for e, _, _ in runs:
        points, times = [], []
        for pose, f in zip(e.poses(cfg), e.keyframes):
            points.append(pose)
            times.append(f.duration)
            if f.hold:
                points.append(pose)
                times.append(f.hold)
        points.append(stand)
        times.append(0.8)
        ramps.append(_Ramp(stand, points, times, 0.0))
        length = max(length, sum(times))

    # start: standing, settled
    root = robot.data.default_root_state.clone()
    root[:, :3] += scene.env_origins
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(stand_t.repeat(len(runs), 1), torch.zeros_like(robot.data.joint_pos))
    robot.set_joint_position_target(stand_t.repeat(len(runs), 1))
    scene.write_data_to_sim()
    for _ in range(int(1.0 / PHYSICS_DT)):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(PHYSICS_DT)
    print("[mcdog] settled, playing the emotes", flush=True)

    bodies = contacts.body_names
    foot_ids = [bodies.index(f) for f in FEET]
    rbody = robot.body_names
    foot_rb = [rbody.index(f) for f in FEET]
    masses = robot.root_physx_view.get_masses().to(sim.device)       # (N, B)
    n = len(runs)
    max_tilt = np.zeros(n)
    min_margin = np.full(n, math.inf)
    min_height = np.full(n, math.inf)
    touched = [set() for _ in range(n)]
    contact_set = [frozenset()] * n
    contact_since = np.zeros(n)
    fps = 25
    frame_every = max(1, round(1.0 / (fps * PHYSICS_DT)))
    steps = int((length + 1.0) / PHYSICS_DT)
    for k in range(steps):
        t = k * PHYSICS_DT
        if k % DECIMATION == 0:
            targets = []
            for r in ramps:
                q, _ = r(t)
                targets.append([q[nm] for nm in jn])
            robot.set_joint_position_target(torch.tensor(targets, device=sim.device))
        scene.write_data_to_sim()
        render = bool(videos) and k % frame_every == 0
        sim.step(render=render)
        scene.update(PHYSICS_DT)
        if render:
            for v in videos.values():
                v.grab()
        if k % 400 == 0:
            print(f"[mcdog] t = {t:.1f} / {steps * PHYSICS_DT:.1f} s", flush=True)
        if k % 2:
            continue
        g = robot.data.projected_gravity_b.cpu().numpy()
        max_tilt = np.maximum(max_tilt, np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))))
        z = (robot.data.root_pos_w[:, 2]).cpu().numpy()
        min_height = np.minimum(min_height, z)
        f = contacts.data.net_forces_w.norm(dim=-1).cpu().numpy()              # (N, B)
        com = ((robot.data.body_com_pos_w * masses[..., None]).sum(1) / masses.sum(1, keepdim=True)).cpu().numpy()
        feet = robot.data.body_pos_w[:, foot_rb, :2].cpu().numpy()
        for i in range(n):
            down = frozenset(j for j, b in enumerate(foot_ids) if f[i, b] > 0.5)
            for b, name in enumerate(bodies):
                if b not in foot_ids and f[i, b] > 0.5:
                    touched[i].add(name)
            if down != contact_set[i]:
                contact_set[i], contact_since[i] = down, t
            if len(down) >= 3 and t - contact_since[i] >= 0.1:
                min_margin[i] = min(min_margin[i], support_margin(com[i], [feet[i, j] for j in down]))

    ok = True
    print(f"[mcdog] {len(emotes)} emotes x {len(variants)} variants, PWM servo model, {steps * PHYSICS_DT:.1f} s")
    for i, (e, vn, _) in enumerate(runs):
        unexpected = sorted(b for b in touched[i] if b not in e.allow_contact)
        bad = max_tilt[i] > 45 or bool(unexpected)
        ok &= not bad
        print(f"{e.name if vn == 'nominal' else '':10s} {vn:22s} tilt {max_tilt[i]:5.1f} deg  margin "
              f"{min_margin[i] * 100:5.1f} cm  min height {min_height[i]:.3f} m  "
              f"contact {', '.join(sorted(touched[i])) or 'feet only'}  {'FAIL' if bad else 'ok'}", flush=True)
        if i in videos:
            videos[i].write(os.path.join(args_cli.video, e.name), fps,
                            f"{e.name} (Isaac Lab, PWM servos): tilt {max_tilt[i]:.1f} deg, "
                            f"margin {min_margin[i] * 100:.1f} cm")
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
