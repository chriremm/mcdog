"""Record getting up with the recovery policy and walking off with the walking policy, like the robot does it.

    python sim/isaaclab/scripts/record_getup.py --headless --enable_cameras \
        --task Mcdog-Velocity-Flat-Gait-PwmV31AirVar-Play-v0 --load_run 2026-11-18_11-17-00_v31_airvarb \
        --checkpoint model_53099.pt --recovery_ckpt <mcdog_recovery run>/model_9900.pt \
        --video site/assets/sim/v78_getup.mp4 --out site/assets/sim/v78_getup.json

One robot in the WALKING policy's env (its actuator and sensor model), self-collisions on as in
Mcdog-Recovery-v0, no terminations. The run follows the robot's controller (python/mcdog/controller.py):
  * lying: the robot is put down on its side (``--roll``) and the servos give way (targets follow the
    measured joints) for ``--pre_settle`` s unrecorded and until ``--t_recover``
  * RECOVER: the recovery policy (42 inputs: ang vel, gravity, joint pos/vel from the env's own delayed
    sensor observations + its last action; targets = default + 0.5 * action, no filter)
  * upright (tilt < 20 deg) and sum |q - stand| < 1.2 rad for 0.5 s: 0.5 s ramp into the stand pose
  * WALK from ``--t_walk`` (or when the ramp ends): walking policy with zero command, a fresh action
    filter and no previous action; ``--cmd`` from ``--t_cmd`` on
The JSON has the same frames as record_motion.py plus the mode of every frame.
"""
import argparse
import json
import math
import os
import subprocess
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Mcdog-Velocity-Flat-Gait-PwmV31AirVar-Play-v0")
parser.add_argument("--load_run", default=".*")
parser.add_argument("--checkpoint", default="model_.*.pt")
parser.add_argument("--recovery_ckpt", required=True, help="rsl_rl checkpoint of Mcdog-Recovery-v0")
parser.add_argument("--roll", type=float, default=-90.0, help="deg, start lying on the side (-90 = right side down)")
parser.add_argument("--yaw", type=float, default=0.0, help="deg, start heading")
parser.add_argument("--init_pose", default="stand", choices=["stand", "crouch"],
                    help="joint angles when it is put down (robot.yaml poses), then the servos give way")
parser.add_argument("--pre_settle", type=float, default=1.0, help="s lying before the recording starts")
parser.add_argument("--t_recover", type=float, default=1.5, help="s, recovery policy starts")
parser.add_argument("--t_walk", type=float, default=3.3, help="s, walking policy takes over (not before the stand)")
parser.add_argument("--t_cmd", type=float, default=5.0, help="s, walking command starts")
parser.add_argument("--cmd", default="0.26,0,0", help="vx,vy,wz from --t_cmd")
parser.add_argument("--duration", type=float, default=8.0)
parser.add_argument("--out", default="site/assets/sim/v78_getup.json")
parser.add_argument("--video", default=None)
parser.add_argument("--video_size", default="720x1080")
parser.add_argument("--video_fps", type=int, default=30)
parser.add_argument("--video_cam", default="0,50,0.5", help="az_deg (world, from +x),el_deg,dist_m")
parser.add_argument("--video_crf", type=int, default=24)
parser.add_argument("--video_tau", type=float, default=0.5)
parser.add_argument("--video_shift", type=float, default=0.12)
parser.add_argument("--video_frames", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401

UPRIGHT_TILT, POSE_TOL, HOLD_S, RAMP_S = math.radians(20), 1.2, 0.5, 0.5   # controller.py defaults
REC_SCALE, REC_CLIP = 0.5, 10.0                                            # Mcdog-Recovery-v0 action


def recovery_actor(path: str, device):
    sd = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
    layers, i = [], 0
    while f"actor.{i}.weight" in sd:
        lin = torch.nn.Linear(sd[f"actor.{i}.weight"].shape[1], sd[f"actor.{i}.weight"].shape[0])
        lin.weight.data, lin.bias.data = sd[f"actor.{i}.weight"], sd[f"actor.{i}.bias"]
        layers += [lin, torch.nn.ELU()]
        i += 2
    return torch.nn.Sequential(*layers[:-1]).to(device).eval()


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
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
    c.debug_vis = False
    env_cfg.episode_length_s = args_cli.pre_settle + args_cli.duration + 10.0
    for name in list(vars(env_cfg.terminations)):              # lying on the side is the point here
        if not name.startswith("_") and name != "time_out":
            setattr(env_cfg.terminations, name, None)
    robot_cfg = env_cfg.scene.robot                            # as in Mcdog-Recovery-v0
    props = robot_cfg.spawn.articulation_props.replace(enabled_self_collisions=True, solver_velocity_iteration_count=1)
    env_cfg.scene.robot = robot_cfg.replace(spawn=robot_cfg.spawn.replace(articulation_props=props))
    for name in ("contact_forces", "height_scanner"):
        sensor = getattr(env_cfg.scene, name, None)
        if sensor is not None:
            sensor.debug_vis = False
    if args_cli.video:
        w_px, h_px = (int(v) for v in args_cli.video_size.lower().split("x"))
        env_cfg.viewer.resolution = (w_px, h_px)
        env_cfg.viewer.origin_type = "world"

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    ckpt = get_checkpoint_path(root, args_cli.load_run, args_cli.checkpoint)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    walk_policy = runner.get_inference_policy(device=env.unwrapped.device)
    uw = env.unwrapped
    dev = uw.device
    rec_policy = recovery_actor(args_cli.recovery_ckpt, dev)
    robot, cmd = uw.scene["robot"], uw.command_manager.get_term("base_velocity")
    act = uw.action_manager.get_term("joint_pos")
    dt = float(uw.step_dt)
    jids = act._joint_ids
    default = robot.data.default_joint_pos[0, jids].clone()
    scale_walk = float(act.cfg.scale)
    filter_alpha = float(getattr(act.cfg, "filter_alpha", 0.0))
    if hasattr(act.cfg, "filter_alpha"):
        act.cfg.filter_alpha = 0.0                             # recovery: targets unfiltered
    if hasattr(act, "bias"):
        act.bias[:] = 0.0

    # slices of the walking observation that the recovery policy sees as well
    names = uw.observation_manager.active_terms["policy"]
    dims = [int(d[0]) for d in uw.observation_manager.group_obs_term_dim["policy"]]
    sl, o = {}, 0
    for n, d in zip(names, dims):
        sl[n] = slice(o, o + d)
        o += d
    print(f"[getup] walking obs terms {dict(zip(names, dims))}")

    def rec_obs(od, last):
        obs = od["policy"]
        return torch.cat([obs[0, sl["base_ang_vel"]].clamp(-20, 20), obs[0, sl["projected_gravity"]],
                          obs[0, sl["joint_pos"]], obs[0, sl["joint_vel"]].clamp(-30, 30), last]).unsqueeze(0)

    def step_targets(q):
        """One policy step with joint targets q (rad) through the walking env's action term."""
        a = ((q - default) / scale_walk).unsqueeze(0)
        cmd.vel_command_b[:] = 0.0
        out = uw.step(a)
        return TensorDict({k: v for k, v in out[0].items()}, batch_size=[1])

    # put the robot down on its side
    obs = env.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    if not isinstance(obs, TensorDict):
        raise SystemExit("needs an rsl_rl version with TensorDict observations")
    origin = uw.scene.env_origins[0]
    pose = robot.data.default_root_state[:, :7].clone()
    pose[:, :3] = origin + torch.tensor([0.0, 0.0, 0.10], device=dev)
    pose[:, 3:7] = quat_from_euler_xyz(torch.tensor([math.radians(args_cli.roll)], device=dev),
                                       torch.tensor([0.0], device=dev), torch.tensor([math.radians(args_cli.yaw)], device=dev))
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = robot.data.default_joint_pos.clone()
    if args_cli.init_pose == "crouch":                         # robot.yaml crouch: HFE 1.1, KFE -2.2
        for i, n in enumerate(robot.joint_names):
            q0[0, i] = 1.1 if n.endswith("HFE") else (-2.2 if n.endswith("KFE") else q0[0, i])
    robot.write_joint_state_to_sim(q0, torch.zeros_like(robot.data.default_joint_vel))
    for _ in range(int(round(args_cli.pre_settle / dt))):     # servos give way: targets follow the joints
        obs = step_targets(robot.data.joint_pos[0, jids].clone())

    def yaw_of():
        w, x, y, z = robot.data.root_quat_w[0].tolist()
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    video, render_frame = None, None
    if args_cli.video:
        az, el, dist = (float(v) for v in args_cli.video_cam.split(","))
        az, el = math.radians(az), math.radians(el)
        cam_off = [dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)]
        look_z, org = 0.08, origin.tolist()
        p0 = robot.data.root_pos_w[0].tolist()
        cam_xy, cam_v, last_p = p0[:2], [0.0, 0.0], p0[:2]
        alpha = 1.0 - math.exp(-dt / args_cli.video_tau)
        shift = [args_cli.video_shift * math.cos(az), args_cli.video_shift * math.sin(az)]

        def render_frame():
            p = robot.data.root_pos_w[0].tolist()
            for i in range(2):
                cam_v[i] += alpha * ((p[i] - last_p[i]) / dt - cam_v[i])
                cam_xy[i] += alpha * (p[i] - cam_xy[i])
                last_p[i] = p[i]
            target = [cam_xy[0] + args_cli.video_tau * cam_v[0] + shift[0],
                      cam_xy[1] + args_cli.video_tau * cam_v[1] + shift[1], org[2] + look_z]
            uw.sim.set_camera_view([t + o for t, o in zip(target, cam_off)], target)
            uw.sim.render()
            img = uw.render()
            try:
                video.stdin.write(img[:, :, :3].tobytes())
            except BrokenPipeError:
                pass

        os.makedirs(os.path.dirname(os.path.abspath(args_cli.video)), exist_ok=True)
        video = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_px}x{h_px}",
             "-r", f"{1.0 / dt:g}", "-i", "-", "-an", "-r", str(args_cli.video_fps),
             *(["-frames:v", str(args_cli.video_frames)] if args_cli.video_frames else []), "-c:v", "libx264",
             "-preset", "slow", "-crf", str(args_cli.video_crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             args_cli.video], stdin=subprocess.PIPE)
        for _ in range(10):
            tgt = [p0[0] + shift[0], p0[1] + shift[1], org[2] + look_z]
            uw.sim.set_camera_view([t + o for t, o in zip(tgt, cam_off)], tgt)
            uw.sim.render()
            uw.render()

    stand = default.clone()
    walk_cmd = [float(v) for v in args_cli.cmd.split(",")]
    mode, last_rec, ok_since, ramp, ramp_t0, targets = "lying", torch.zeros(12, device=dev), None, None, None, None
    frames, modes, events = [], [], {}
    for k in range(int(round(args_cli.duration / dt))):
        t = k * dt
        if mode == "lying" and t >= args_cli.t_recover:
            mode, events["recover"] = "recover", round(t, 2)
        if mode == "recover":
            g = robot.data.projected_gravity_b[0]
            tilt = math.acos(max(-1.0, min(1.0, -float(g[2]))))
            dev_q = float((robot.data.joint_pos[0, jids] - stand).abs().sum())
            if tilt < UPRIGHT_TILT and dev_q < POSE_TOL:
                ok_since = t if ok_since is None else ok_since
                if t - ok_since >= HOLD_S:
                    mode, ramp, ramp_t0, events["standing_up"] = "standing_up", targets.clone(), t, round(t, 2)
            else:
                ok_since = None
        if mode == "standing_up" and t - ramp_t0 >= RAMP_S:
            mode, events["stand"] = "stand", round(t, 2)
        if mode == "stand" and t >= args_cli.t_walk:
            mode, events["walk"] = "walk", round(t, 2)
            if hasattr(act.cfg, "filter_alpha"):                  # a walk starts like in training / on the robot
                act.cfg.filter_alpha = filter_alpha
            if getattr(act, "_filtered", None) is not None:
                off = act._offset if isinstance(act._offset, torch.Tensor) else torch.full_like(act._filtered, act._offset)
                act._filtered[:] = off
            act._raw_actions.zero_()
            uw.action_manager._action.zero_()
            obs = obs.clone()
            obs["policy"][0, sl["actions"]] = 0.0
            events["heading_at_walk_deg"] = round(math.degrees(yaw_of()), 1)

        if mode == "lying":
            targets = robot.data.joint_pos[0, jids].clone()
            obs = step_targets(targets)
        elif mode == "recover":
            with torch.inference_mode():
                a = rec_policy(rec_obs(obs, last_rec))[0].clamp(-REC_CLIP, REC_CLIP)
            last_rec = a.clone()
            targets = default + REC_SCALE * a
            obs = step_targets(targets)
        elif mode in ("standing_up", "stand"):
            f = min(1.0, (t - ramp_t0) / RAMP_S)
            targets = ramp + f * (stand - ramp)
            obs = step_targets(targets)
        else:
            c_now = walk_cmd if t >= args_cli.t_cmd else [0.0, 0.0, 0.0]
            cmd.vel_command_b[:] = torch.tensor(c_now, device=dev)
            obs = obs.clone()                                     # (inference tensors are read-only)
            obs["policy"][0, sl["velocity_commands"]] = cmd.vel_command_b[0]
            with torch.inference_mode():
                obs, _, _, _ = env.step(walk_policy(obs))
        p = (robot.data.root_pos_w[0] - origin).tolist()
        frames.append([round(v, 4) for v in p] + [round(v, 4) for v in robot.data.root_quat_w[0].tolist()]
                      + [round(v, 4) for v in robot.data.joint_pos[0].tolist()])
        modes.append(mode)
        if render_frame is not None:
            render_frame()
    if "walk" not in events:
        print(f"[getup] WARNING: never reached the walk, last mode {mode}")
    events["heading_end_deg"] = round(math.degrees(yaw_of()), 1)
    print(f"[getup] events {events}", flush=True)
    if video is not None:
        try:
            video.stdin.close()
        except BrokenPipeError:
            pass
        video.wait()
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as fh:
        json.dump({"dt": dt, "joint_names": list(robot.joint_names), "policy": os.path.relpath(ckpt),
                   "recovery_policy": args_cli.recovery_ckpt, "events": events, "cmd": walk_cmd,
                   "t_cmd": args_cli.t_cmd, "modes": modes, "frames": frames}, fh, separators=(",", ":"))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
