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
parser.add_argument("--out", default="site/assets/gait.json")
parser.add_argument("--hold_heading", type=float, default=0.0,
                    help="gain (1/s): while the script asks for no turn, wz = gain * heading error, so the "
                         "robot keeps facing +x (the policy drifts when walking backwards); 0 = off")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401


def command_at(t: float, phases: list[tuple[float, list[float]]]) -> list[float]:
    """[vx, vy, wz] at time t: each phase ramps linearly from the previous phase's command."""
    start, prev = 0.0, [0.0, 0.0, 0.0]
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


def main():
    phases = [parse_phase(p) for p in args_cli.script.split(",")]
    total = sum(d for d, _ in phases)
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
    env_cfg.episode_length_s = total + 5.0

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    ckpt = get_checkpoint_path(root, args_cli.load_run, args_cli.checkpoint)
    print(f"[mcdog] recording {ckpt}")
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    uw = env.unwrapped
    robot, cmd = uw.scene["robot"], uw.command_manager.get_term("base_velocity")
    dt = float(uw.step_dt)
    obs = env.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    frames = []
    for k in range(int(round(total / dt))):
        c = command_at(k * dt, phases)
        if args_cli.hold_heading > 0 and abs(c[2]) < 1e-6:
            w, x, y, z = robot.data.root_quat_w[0].tolist()
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c[2] = max(-0.8, min(0.8, -args_cli.hold_heading * yaw))
        cmd.vel_command_b[:] = torch.tensor(c, device=uw.device)
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        if bool(dones[0]):
            print(f"[mcdog] WARNING: episode ended at t = {k * dt:.2f} s (fell?) - recording stops")
            break
        p = (robot.data.root_pos_w[0] - uw.scene.env_origins[0]).tolist()
        q = robot.data.root_quat_w[0].tolist()                   # w, x, y, z
        frames.append([round(v, 4) for v in p] + [round(v, 4) for v in q]
                      + [round(v, 4) for v in robot.data.joint_pos[0].tolist()])
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as fh:
        json.dump({"dt": dt, "joint_names": list(robot.joint_names), "phases": phases,
                   "policy": os.path.relpath(ckpt), "frames": frames}, fh, separators=(",", ":"))
    xs, zs = [f[0] for f in frames], [f[2] for f in frames]
    print(f"[mcdog] wrote {args_cli.out}: {len(frames)} frames ({len(frames) * dt:.1f} s), "
          f"x {min(xs):.2f} .. {max(xs):.2f} m, base z {min(zs):.3f}..{max(zs):.3f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
