"""Sanity check of the robot asset BEFORE training (run this after every URDF import).

    ./isaaclab.sh -p sim/isaaclab/scripts/check_asset.py              # with viewer
    ./isaaclab.sh -p sim/isaaclab/scripts/check_asset.py --headless

Spawns a few robots on flat ground, holds the stand pose (zero actions) and
reports: joint/body names and order, masses, joint limits, base height over
time and the joint torque needed to stand. Exits 1 if the robot falls over or
sinks far below the design stand height.
"""
import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("--expected_height", type=float, default=0.158, help="m, base_link height in the stand pose")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401
from mcdog_lab.paths import isaac_urdf_path  # noqa: E402

TASK = "Mcdog-Velocity-Flat-Play-v0"


def main():
    print(f"[mcdog] URDF for Isaac: {isaac_urdf_path()}")
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0, 0), "y": (0, 0), "yaw": (0, 0)}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    # show the masses of the model, not the randomised ones of the training
    for term in ("add_base_mass", "base_com", "leg_mass", "leg_com"):
        if getattr(env_cfg.events, term, None) is not None:
            setattr(env_cfg.events, term, None)
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env = gym.make(TASK, cfg=env_cfg)
    uw = env.unwrapped
    robot = uw.scene["robot"]

    print(f"[mcdog] joints ({robot.num_joints}): {robot.joint_names}")
    print(f"[mcdog] bodies ({robot.num_bodies}): {robot.body_names}")
    masses = robot.root_physx_view.get_masses()[0]
    print(f"[mcdog] total mass {masses.sum().item():.3f} kg")
    for n, m in zip(robot.body_names, masses.tolist()):
        print(f"           {n:12s} {m*1e3:8.1f} g")
    lim = robot.data.soft_joint_pos_limits[0]
    for i, n in enumerate(robot.joint_names):
        print(f"           {n:8s} [{lim[i,0].item():+.2f}, {lim[i,1].item():+.2f}] rad  "
              f"default {robot.data.default_joint_pos[0, i].item():+.2f}")

    env.reset()
    zeros = torch.zeros(uw.num_envs, uw.action_manager.total_action_dim, device=uw.device)
    steps = int(args_cli.seconds / uw.step_dt)
    heights = []
    tau_max = torch.zeros(robot.num_joints, device=uw.device)
    for k in range(steps):
        env.step(zeros)
        heights.append(robot.data.root_pos_w[:, 2].mean().item())
        if k > steps // 2:
            tau_max = torch.maximum(tau_max, robot.data.applied_torque.abs().max(dim=0).values)
    h = heights[-1]
    print(f"[mcdog] base height: start {heights[0]:.3f} m, end {h:.3f} m (design {args_cli.expected_height} m)")
    for i, n in enumerate(robot.joint_names):
        print(f"           {n:8s} |tau| {tau_max[i].item():.3f} Nm")
    tilt = robot.data.projected_gravity_b[:, 2].mean().item()
    ok = h > 0.6 * args_cli.expected_height and tilt < -0.95
    print("[mcdog] OK - ready to train" if ok else "[mcdog] FAILED - robot sinks or tips over, check the URDF")
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
