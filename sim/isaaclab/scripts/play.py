"""Play a trained policy and export it for the robot.

    ./isaaclab.sh -p sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Play-v0            # latest run
    ./isaaclab.sh -p sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Play-v0 --export_only --headless

Writes <run>/exported/policy.onnx and <run>/exported/deploy.yaml. Copy both to
the robot and start ``ros2 launch mcdog_bringup robot.launch.py deploy:=.../deploy.yaml``.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Mcdog-Velocity-Flat-Play-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--load_run", default=".*")
parser.add_argument("--checkpoint", default="model_.*.pt")
parser.add_argument("--export_only", action="store_true", help="export and quit")
parser.add_argument("--steps", type=int, default=0, help="stop after N steps (0 = until closed)")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_onnx  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401

SUPPORTED = {"base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"}


def deploy_spec(env, env_cfg, agent_cfg) -> dict:
    """Everything the robot needs to rebuild the observation and apply the action."""
    uw = env.unwrapped
    robot = uw.scene["robot"]
    om = uw.observation_manager
    names = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    cfgs = om._group_obs_term_cfgs["policy"]  # noqa: SLF001 - no public accessor
    terms = []
    for n, d, c in zip(names, dims, cfgs):
        if n not in SUPPORTED:
            raise RuntimeError(f"observation term {n!r} is not available on the robot - remove it from the env cfg")
        if getattr(c, "history_length", 0):
            raise RuntimeError(f"observation history on {n!r} is not supported by the robot runtime yet")
        scale = c.scale if isinstance(c.scale, (int, float)) else (1.0 if c.scale is None else None)
        if scale is None:
            raise RuntimeError(f"per-element scale on {n!r} not supported")
        terms.append({"name": n, "dim": int(d[0]), "scale": float(scale),
                      "clip": list(c.clip) if c.clip else None})
    act = env_cfg.actions.joint_pos
    act_term = uw.action_manager.get_term("joint_pos")
    joint_names = list(getattr(act_term, "_joint_names", robot.joint_names))
    ids = [robot.joint_names.index(n) for n in joint_names]
    default = robot.data.default_joint_pos[0, ids].cpu().tolist()
    actuator = env_cfg.scene.robot.actuators["legs"]
    r = env_cfg.commands.base_velocity.ranges
    return {
        "task": args_cli.task,
        "joint_names": joint_names,
        "default_joint_pos": [round(v, 6) for v in default],
        "action_scale": float(act.scale),
        "action_clip": agent_cfg.clip_actions,
        "action_filter": float(getattr(act, "filter_alpha", 0.0)),
        "control_dt": float(uw.step_dt),
        "observations": terms,
        "command_ranges": {"lin_vel_x": list(r.lin_vel_x), "lin_vel_y": list(r.lin_vel_y),
                           "ang_vel_z": list(r.ang_vel_z)},
        "stiffness": float(actuator.stiffness),
        "damping": float(actuator.damping),
    }


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    ckpt = get_checkpoint_path(root, args_cli.load_run, args_cli.checkpoint)
    print(f"[mcdog] loading {ckpt}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    except TypeError:
        env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    out = os.path.join(os.path.dirname(ckpt), "exported")
    os.makedirs(out, exist_ok=True)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic
    export_policy_as_onnx(policy_nn, normalizer=getattr(runner, "obs_normalizer", None), path=out,
                          filename="policy.onnx")
    with open(os.path.join(out, "deploy.yaml"), "w") as fh:
        fh.write(f"# exported from {ckpt}\n")
        yaml.safe_dump(deploy_spec(env, env_cfg, agent_cfg), fh, sort_keys=False)
    print(f"[mcdog] exported policy.onnx + deploy.yaml to {out}")
    if args_cli.export_only:
        env.close()
        return

    obs = env.get_observations()
    obs = obs[0] if isinstance(obs, tuple) else obs
    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        step += 1
        if args_cli.steps and step >= args_cli.steps:
            break
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
