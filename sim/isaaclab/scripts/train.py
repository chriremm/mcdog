"""Train a mcdog locomotion policy with RSL-RL PPO.

    ./isaaclab.sh -p /path/to/mcdog/sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless

Logs and checkpoints go to logs/rsl_rl/<experiment>/<date_time>/ (in the current directory).
"""
import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Mcdog-Velocity-Flat-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--run_name", default="", help="suffix of the log directory")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--load_run", default=".*", help="run directory regex when resuming")
parser.add_argument("--checkpoint", default="model_.*.pt", help="checkpoint regex when resuming")
parser.add_argument("--logger", choices=["tensorboard", "wandb"], default=None,
                    help="default: the agent config (tensorboard). wandb also writes the TensorBoard files")
parser.add_argument("--wandb_project", default="mcdog",
                    help="W&B project; kept separate from rsl_rl's default 'isaaclab'")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- everything below needs the running simulation app ----------------------------------
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401  (registers the environments)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.device = args_cli.device or agent_cfg.device
    env_cfg.seed = agent_cfg.seed

    root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = os.path.join(root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                           + (f"_{args_cli.run_name}" if args_cli.run_name else ""))
    print(f"[mcdog] logging to {log_dir}")
    if args_cli.logger:
        agent_cfg.logger = args_cli.logger
    if agent_cfg.logger == "wandb":
        agent_cfg.wandb_project = args_cli.wandb_project
        os.environ.setdefault("WANDB_RUN_GROUP", agent_cfg.experiment_name)  # one group per task
        os.environ.setdefault("WANDB_DIR", os.path.abspath("logs"))         # keep wandb/ out of the repo root
        print(f"[mcdog] W&B project {agent_cfg.wandb_project}, group {os.environ['WANDB_RUN_GROUP']}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    except TypeError:  # older isaaclab_rl
        env = RslRlVecEnvWrapper(env)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        path = get_checkpoint_path(root, args_cli.load_run, args_cli.checkpoint)
        print(f"[mcdog] resuming from {path}")
        runner.load(path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
