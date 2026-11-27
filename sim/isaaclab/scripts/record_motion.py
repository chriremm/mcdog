"""Record a trained policy following a scripted velocity command, for animations (website intro).

    python sim/isaaclab/scripts/record_motion.py --headless                      # latest fast run
    python sim/isaaclab/scripts/record_motion.py --headless --script "1:0,4:0.35,0.6:0,2.5:0"
    python sim/isaaclab/scripts/record_motion.py --headless --script "1:0:0:0,4:0:0:0.6,1:0:0:0" \
        --out site/assets/gait_turn.json                                       # turn left on the spot

Runs ONE robot without pushes or observation noise. ``--script`` is a list of
``duration_s:vx[:vy[:wz]]`` phases (m/s, m/s, rad/s; linear ramps between phases, vy and wz
default to 0). Writes a JSON with the root pose
and the joint angles of every policy step (50 Hz) to ``--out`` (default site/assets/gait.json):

    {"dt": 0.02, "joint_names": [...], "frames": [[x, y, z, qw, qx, qy, qz, q_joint...], ...],
     "phases": [...], "policy": "<checkpoint>"}

``--video out.mp4`` (needs ``--enable_cameras``) also renders the same run with the viewport camera:
one image after every policy step, so video frame k shows JSON frame k (t = k * dt, 50 fps raw), encoded
by ffmpeg to H.264 at ``--video_fps``. The camera follows the robot's x/y (smoothed, fixed height, like
a hand-held phone) from ``--video_cam az_deg,el_deg,dist_m`` (az from the robot's start heading +x,
counter-clockwise, 45 = front-left); turning on the spot leaves it where it is.
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Mcdog-Velocity-Flat-Fast-Play-v0")
parser.add_argument("--load_run", default=".*")
parser.add_argument("--checkpoint", default="model_.*.pt")
parser.add_argument("--script", default="1.0:0,4.0:0.35,0.6:0,2.5:0",
                    help="phases duration_s:vx[:vy[:wz]] (ramped linearly from the previous phase)")
parser.add_argument("--command_csv", default=None,
                    help="CSV with columns t,vx,vy,wz (s, m/s, m/s, rad/s): the command at every step is interpolated "
                         "from it instead of --script (e.g. a turn rate taken from a real robot's log)")
parser.add_argument("--yaw_gain", type=float, default=0.0,
                    help="with a 'yaw' column (rad from the start) in --command_csv: wz += gain * (yaw - robot yaw), "
                         "so the heading follows the log although the policy turns slower than commanded")
parser.add_argument("--wz_max", type=float, default=0.6, help="clip of the turn command with --yaw_gain")
parser.add_argument("--out", default="site/assets/gait.json")
parser.add_argument("--hold_heading", type=float, default=0.0,
                    help="gain (1/s): while the script asks for no turn, wz = gain * heading error, so the "
                         "robot keeps facing +x (the policy drifts when walking backwards); 0 = off")
parser.add_argument("--video", default=None, help="also render an mp4 (needs --enable_cameras)")
parser.add_argument("--video_size", default="720x1080", help="width x height")
parser.add_argument("--video_fps", type=int, default=30)
parser.add_argument("--video_cam", default="45,40,1.0", help="az_deg,el_deg,dist_m relative to the robot")
parser.add_argument("--video_crf", type=int, default=24)
parser.add_argument("--video_tau", type=float, default=0.25, help="camera follow smoothing (s)")
parser.add_argument("--video_lead", action="store_true",
                    help="the smoothed camera also leads by the smoothed velocity * tau: soft, but no lag while "
                         "the robot walks at a steady speed (it stays where --video_cam puts it)")
parser.add_argument("--video_shift", type=float, default=0.0,
                    help="aim this far (m) from the robot toward the camera: the robot sits higher in the frame")
parser.add_argument("--video_frames", type=int, default=0, help="cut the video to exactly this many frames")
parser.add_argument("--pre_roll", type=float, default=0.0,
                    help="s of walking with the first phase's command before t = 0 (not recorded), so the "
                         "recording starts mid-walk; the first phase then holds its command instead of ramping")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import subprocess  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401


def command_at(t: float, phases: list[tuple[float, list[float]]], prev=None) -> list[float]:
    """[vx, vy, wz] at time t: each phase ramps linearly from the previous phase's command."""
    start, prev = 0.0, list(prev) if prev else [0.0, 0.0, 0.0]
    for dur, cmd in phases:
        if t < start + dur:
            a = (t - start) / dur if dur > 0 else 1.0
            return [p + a * (c - p) for p, c in zip(prev, cmd)]
        start, prev = start + dur, cmd
    return prev


def parse_phase(text: str) -> tuple[float, list[float]]:
    v = [float(x) for x in text.split(":")]
    if not 2 <= len(v) <= 4:
        raise SystemExit(f"bad phase {text!r}: expected duration_s:vx[:vy[:wz]]")
    return v[0], (v[1:] + [0.0, 0.0])[:3]


def load_command_csv(path: str):
    import csv
    with open(path) as fh:
        rows = [[float(r[k]) for k in ("t", "vx", "vy", "wz", "yaw") if k in r] for r in csv.DictReader(fh)]
    return rows


def csv_command_at(t: float, rows) -> list[float]:
    """[vx, vy, wz(, yaw)] interpolated at time t."""
    if t <= rows[0][0]:
        return list(rows[0][1:])
    for a, b in zip(rows, rows[1:]):
        if t <= b[0]:
            f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 1.0
            return [x + f * (y - x) for x, y in zip(a[1:], b[1:])]
    return list(rows[-1][1:])


def main():
    phases = [parse_phase(p) for p in args_cli.script.split(",")]
    total = sum(d for d, _ in phases)
    cmd_rows = load_command_csv(args_cli.command_csv) if args_cli.command_csv else None
    if cmd_rows:
        total = cmd_rows[-1][0]
        phases = [(total, cmd_rows[0][1:4])]              # pre-roll holds the CSV's first command
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    # one quiet robot: no pushes, no noise, no random commands, start at the origin facing +x
    env_cfg.observations.policy.enable_corruption = False
    for term in ("push_robot", "base_external_force_torque"):
        if getattr(env_cfg.events, term, None) is not None:
            setattr(env_cfg.events, term, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    c = env_cfg.commands.base_velocity
    c.resampling_time_range = (1.0e6, 1.0e6)
    c.rel_standing_envs, c.heading_command = 0.0, False
    c.ranges.lin_vel_x = c.ranges.lin_vel_y = c.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.episode_length_s = total + args_cli.pre_roll + 5.0
    if args_cli.video:
        c.debug_vis = False
        for name in ("contact_forces", "height_scanner"):
            sensor = getattr(env_cfg.scene, name, None)
            if sensor is not None:
                sensor.debug_vis = False
        w_px, h_px = (int(v) for v in args_cli.video_size.lower().split("x"))
        env_cfg.viewer.resolution = (w_px, h_px)
        env_cfg.viewer.origin_type = "world"

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    ckpt = get_checkpoint_path(root, args_cli.load_run, args_cli.checkpoint)
    print(f"[mcdog] recording {ckpt}")
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    uw = env.unwrapped
    robot, cmd = uw.scene["robot"], uw.command_manager.get_term("base_velocity")
    dt = float(uw.step_dt)
    obs = env.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    def heading_hold(c):
        if args_cli.hold_heading > 0 and abs(c[2]) < 1e-6:
            w, x, y, z = robot.data.root_quat_w[0].tolist()
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c[2] = max(-0.8, min(0.8, -args_cli.hold_heading * yaw))
        return c

    start_cmd = None
    if args_cli.pre_roll > 0:                                # already walking when the recording starts
        start_cmd = phases[0][1]
        for k in range(int(round(args_cli.pre_roll / dt))):
            a = min(1.0, k * dt / 1.0)
            cmd.vel_command_b[:] = torch.tensor(heading_hold([a * v for v in start_cmd]), device=uw.device)
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs))
    frames, commands = [], []
    video = None
    if args_cli.video:
        az, el, dist = (float(v) for v in args_cli.video_cam.split(","))
        az, el = math.radians(az), math.radians(el)
        cam_off = [dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)]
        look_z = 0.08                                            # aim at the body, not at the base frame
        origin = uw.scene.env_origins[0].tolist()
        p0 = robot.data.root_pos_w[0].tolist()
        cam_v = robot.data.root_lin_vel_w[0, :2].tolist() if args_cli.video_lead else [0.0, 0.0]
        cam_xy = [p0[i] - args_cli.video_tau * cam_v[i] for i in range(2)]   # steady state of the smoothing
        last_p = p0[:2]
        alpha = 1.0 - math.exp(-dt / args_cli.video_tau)          # phone-like smoothing
        shift = [args_cli.video_shift * math.cos(az), args_cli.video_shift * math.sin(az)]   # toward the camera

        def render_frame():
            p = robot.data.root_pos_w[0].tolist()
            for i in range(2):
                cam_v[i] += alpha * ((p[i] - last_p[i]) / dt - cam_v[i])
                cam_xy[i] += alpha * (p[i] - cam_xy[i])
                last_p[i] = p[i]
            lead = args_cli.video_tau if args_cli.video_lead else 0.0
            target = [cam_xy[0] + lead * cam_v[0] + shift[0], cam_xy[1] + lead * cam_v[1] + shift[1],
                      origin[2] + look_z]
            uw.sim.set_camera_view([t + o for t, o in zip(target, cam_off)], target)
            uw.sim.render()                                      # the rgb annotator lags one render behind
            img = uw.render()
            try:
                video.stdin.write(img[:, :, :3].tobytes())
            except BrokenPipeError:                              # ffmpeg has its --video_frames
                pass

        os.makedirs(os.path.dirname(os.path.abspath(args_cli.video)), exist_ok=True)
        video = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_px}x{h_px}",
             "-r", f"{1.0 / dt:g}", "-i", "-", "-an", "-r", str(args_cli.video_fps),
             *(["-frames:v", str(args_cli.video_frames)] if args_cli.video_frames else []), "-c:v", "libx264",
             "-preset", "slow", "-crf", str(args_cli.video_crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             args_cli.video], stdin=subprocess.PIPE)
        for _ in range(10):                                      # warm up the renderer (first images are empty)
            uw.sim.set_camera_view([p0[0] + shift[0] + cam_off[0], p0[1] + shift[1] + cam_off[1],
                                    origin[2] + look_z + cam_off[2]], [p0[0] + shift[0], p0[1] + shift[1], origin[2] + look_z])
            uw.sim.render()
            uw.render()
    def robot_yaw():
        w, x, y, z = robot.data.root_quat_w[0].tolist()
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    yaw_prev = robot_yaw()
    yaw_rel = 0.0
    for k in range(int(round(total / dt))):
        if cmd_rows:
            c = csv_command_at(k * dt, cmd_rows)
            if len(c) > 3:
                yaw_ref, c = c[3], c[:3]
                if args_cli.yaw_gain > 0:
                    c[2] = max(-args_cli.wz_max, min(args_cli.wz_max, c[2] + args_cli.yaw_gain * (yaw_ref - yaw_rel)))
        else:
            c = heading_hold(command_at(k * dt, phases, start_cmd))
        commands.append([round(v, 4) for v in c])
        cmd.vel_command_b[:] = torch.tensor(c, device=uw.device)
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        yaw_now = robot_yaw()
        yaw_rel += (yaw_now - yaw_prev + math.pi) % (2 * math.pi) - math.pi
        yaw_prev = yaw_now
        if bool(dones[0]):
            print(f"[mcdog] WARNING: episode ended at t = {k * dt:.2f} s (fell?) - recording stops")
            break
        p = (robot.data.root_pos_w[0] - uw.scene.env_origins[0]).tolist()
        q = robot.data.root_quat_w[0].tolist()                   # w, x, y, z
        frames.append([round(v, 4) for v in p] + [round(v, 4) for v in q]
                      + [round(v, 4) for v in robot.data.joint_pos[0].tolist()])
        if video is not None:
            render_frame()
    if video is not None:
        try:
            video.stdin.close()
        except BrokenPipeError:
            pass
        video.wait()
        print(f"[mcdog] wrote {args_cli.video}: {len(frames)} images at {1.0 / dt:g} Hz -> {args_cli.video_fps} fps")
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as fh:
        json.dump({"dt": dt, "joint_names": list(robot.joint_names), "phases": phases,
                   "policy": os.path.relpath(ckpt), "pre_roll": args_cli.pre_roll, "commands": commands, "frames": frames}, fh, separators=(",", ":"))
    xs, zs = [f[0] for f in frames], [f[2] for f in frames]
    print(f"[mcdog] wrote {args_cli.out}: {len(frames)} frames ({len(frames) * dt:.1f} s), "
          f"x {min(xs):.2f} .. {max(xs):.2f} m, base z {min(zs):.3f}..{max(zs):.3f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
