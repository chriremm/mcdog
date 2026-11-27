"""Straight walking in sim for the gait-symmetry check (docs/gait-symmetry.md): a clean robot plus
copies with ONE known error each, so a drift measured on the robot can be traced to its cause.

    python sim/isaaclab/scripts/gait_symmetry_sim.py --headless \
        --checkpoint_path logs/rsl_rl/mcdog_gait/2026-11-18_04-04-40_v30_smooth/model_50084.pt \
        --task Mcdog-Velocity-Flat-Gait-PwmV30Smooth-Play-v0 --out logs/gait_symmetry/sim_v7.7.npz

All robots get the same scripted command (``--script``, phases ``duration_s:vx[:vy[:wz]]`` as in
record_motion.py, default: stand, forward 0.2, stand, backward 0.15, stand, forward 0.4). Domain
randomisation is OFF (no pushes, fixed friction / masses / gains, no observation noise), the
policy runs open loop on the command (no heading hold). Robot 0 is the clean one; the others
(``--perturb``, default ``all``):

    cal:<joint>:<deg>   hand-calibration error of one joint: the servo reads q + e (the policy
                        sees it), the joint really ends up at target - e (actions.py bias)
    gyro:<deg/s>        constant gyro z bias in the policy's base_ang_vel
    roll:<deg>, pitch:<deg>   IMU board mounted crooked (projected_gravity)

``all`` = cal +-2 deg on each of the 12 joints, gyro +-0.5 deg/s, roll +-2 deg, pitch +-2 deg.
``noise:N`` = N robots with a tiny random error (0.05 deg on one joint): the walk is chaotic, these
show how much the drift scatters by itself (the reference to compare the robot with).

Writes an npz (policy steps, 50 Hz) with, per robot: root position / quaternion (wxyz), joint
angles, targets and applied torques (action-term order), foot contact forces (LF RF LH RH), the command, plus
``labels`` (one per robot) and ``joint_names``. Analyse with
``python tools/gait_symmetry.py sim <npz>``.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Mcdog-Velocity-Flat-Gait-PwmV30Smooth-Play-v0")
parser.add_argument("--checkpoint_path", required=True, help="model_*.pt of the policy on the robot")
parser.add_argument("--script", default="2:0,12:0.2,2:0,12:-0.15,2:0,10:0.4,2:0")
parser.add_argument("--perturb", default="all", help="comma list (see above), 'all' or 'none'")
parser.add_argument("--out", default="logs/gait_symmetry/sim.npz")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import mcdog_lab.tasks  # noqa: E402, F401

FEET = ["LF_foot", "RF_foot", "LH_foot", "RH_foot"]
KEEP_EVENTS = ("reset_base", "reset_robot_joints")


def parse_phase(text: str) -> tuple[float, list[float]]:
    v = [float(x) for x in text.split(":")]
    if not 2 <= len(v) <= 4:
        raise SystemExit(f"bad phase {text!r}: expected duration_s:vx[:vy[:wz]]")
    return v[0], (v[1:] + [0.0, 0.0])[:3]


def command_at(t: float, phases) -> list[float]:
    """Piecewise constant with a 0.5 s ramp into each phase (a gamepad stick is not a step)."""
    start, prev = 0.0, [0.0, 0.0, 0.0]
    for dur, cmd in phases:
        if t < start + dur:
            a = min(1.0, (t - start) / 0.5)
            return [p + a * (c - p) for p, c in zip(prev, cmd)]
        start, prev = start + dur, cmd
    return prev


def perturbations(spec: str, joints: list[str]) -> list[str]:
    if spec == "none":
        return []
    if spec.startswith("noise:"):
        # N robots with a tiny random error (0.05 deg on one random joint): the gait's own scatter
        rng = np.random.default_rng(args_cli.seed)
        names = joints or ["j"] * 12
        return [f"cal:{names[int(rng.integers(len(names)))]}:{rng.choice([-1, 1]) * 0.05:+.2f}"
                for _ in range(int(spec.split(":")[1]))]
    if spec != "all":
        return [s for s in spec.split(",") if s]
    out = [f"cal:{j}:{s}2" for j in joints for s in "+-"]
    return out + ["gyro:+0.5", "gyro:-0.5", "roll:+2", "roll:-2", "pitch:+2", "pitch:-2"]


def main():
    phases = [parse_phase(p) for p in args_cli.script.split(",")]
    total = sum(d for d, _ in phases)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)

    # ---- no randomisation: every robot is the same except for its one error
    for name in list(vars(env_cfg.events)):
        if not name.startswith("_") and name not in KEEP_EVENTS:
            setattr(env_cfg.events, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    for act in env_cfg.scene.robot.actuators.values():
        for attr in ("strength_range", "joint_strength_range"):
            if getattr(act, attr, None) is not None:
                setattr(act, attr, (1.0, 1.0))
    obs = env_cfg.observations.policy
    obs.enable_corruption = False
    for term_name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        term = getattr(obs, term_name, None)
        if term is not None and "max_delay" in (term.params or {}):
            # fixed sensor lag (middle of the trained range), no random bias / tilt: set below per robot
            lag = 0.5 * (float(term.params.get("min_delay", 0.0)) + float(term.params["max_delay"]))
            term.params.update({"min_delay": lag, "max_delay": lag, "bias": 0.0, "tilt": 0.0})
    a = env_cfg.actions.joint_pos
    if hasattr(a, "max_offset"):
        a.max_offset = 0.0
    c = env_cfg.commands.base_velocity
    c.resampling_time_range = (1.0e6, 1.0e6)
    c.rel_standing_envs, c.heading_command = 0.0, False
    c.ranges.lin_vel_x = c.ranges.lin_vel_y = c.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(c, "debug_vis"):
        c.debug_vis = False
    env_cfg.episode_length_s = total + 5.0
    env_cfg.seed = args_cli.seed

    spec = args_cli.perturb
    env_cfg.scene.num_envs = 1 + len(perturbations(spec, ["j"] * 12))
    env_cfg.scene.env_spacing = 2.5
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.abspath(args_cli.checkpoint_path))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    uw = env.unwrapped
    robot = uw.scene["robot"]
    act_term = uw.action_manager.get_term("joint_pos")
    joints_cfg = list(act_term._joint_names)
    labels = ["clean"] + perturbations(spec, joints_cfg)
    assert len(labels) == uw.num_envs, (len(labels), uw.num_envs)
    print(f"[gait_symmetry] {uw.num_envs} robots: {', '.join(labels)}")

    # sensor terms (mcdog_obs.sensor_obs instances) to set gyro bias / IMU tilt per robot
    om = uw.observation_manager
    names = om.active_terms["policy"]
    cfgs = om._group_obs_term_cfgs["policy"]
    sensors = {n: cfg_.func for n, cfg_ in zip(names, cfgs)}
    obs_ = env.get_observations()
    obs_ = obs_[0] if isinstance(obs_, tuple) else obs_   # first call allocates the sensor buffers

    def apply_errors():
        bias = torch.zeros_like(act_term.bias)
        gyro = sensors["base_ang_vel"]
        grav = sensors["projected_gravity"]
        if getattr(gyro, "_bias", None) is not None:
            gyro._bias.zero_()
        rot = torch.eye(3, device=uw.device).repeat(uw.num_envs, 1, 1)
        for e, lab in enumerate(labels):
            kind, *v = lab.split(":")
            if kind == "cal":
                bias[e, joints_cfg.index(v[0])] = math.radians(float(v[1]))
            elif kind == "gyro":
                gyro._bias[e, 2] = math.radians(float(v[0]))
            elif kind in ("roll", "pitch"):
                ang = math.radians(float(v[0]))
                ca, sa = math.cos(ang), math.sin(ang)
                r = [[1, 0, 0], [0, ca, -sa], [0, sa, ca]] if kind == "roll" else [[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]
                rot[e] = torch.tensor(r, device=uw.device, dtype=torch.float32)
        act_term.bias[:] = bias
        grav._rot = rot

    apply_errors()
    cmd_term = uw.command_manager.get_term("base_velocity")
    contact = uw.scene["contact_forces"]
    foot_ids = [contact.body_names.index(f) for f in FEET]
    dt = float(uw.step_dt)
    n_steps = int(round(total / dt))
    E = uw.num_envs
    rec = {k: [] for k in ("pos", "quat", "q", "q_target", "tau", "f_foot", "cmd", "alive")}
    alive = torch.ones(E, dtype=torch.bool, device=uw.device)
    for k in range(n_steps):
        cmd = torch.tensor(command_at(k * dt, phases), device=uw.device)
        cmd_term.vel_command_b[:] = cmd
        with torch.inference_mode():
            obs_, _, dones, _ = env.step(policy(obs_))
        alive &= ~dones.bool()
        apply_errors()   # a reset inside step resamples them
        rec["pos"].append((robot.data.root_pos_w - uw.scene.env_origins).cpu().numpy())
        rec["quat"].append(robot.data.root_quat_w.cpu().numpy())
        rec["q"].append(robot.data.joint_pos[:, act_term._joint_ids].cpu().numpy())
        rec["q_target"].append(act_term.processed_actions.cpu().numpy())
        rec["tau"].append(robot.data.applied_torque[:, act_term._joint_ids].cpu().numpy())
        rec["f_foot"].append(contact.data.net_forces_w[:, foot_ids, 2].cpu().numpy())
        rec["cmd"].append(np.tile(cmd.cpu().numpy(), (E, 1)))
        rec["alive"].append(alive.cpu().numpy().copy())
    out = {k: np.stack(v, 1).astype(np.float32 if k != "alive" else bool) for k, v in rec.items()}  # (E, T, ...)
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)) or ".", exist_ok=True)
    np.savez_compressed(args_cli.out, dt=dt, labels=np.array(labels), joint_names=np.array(joints_cfg),
                        feet=np.array([f[:2] for f in FEET]), phases=np.array(args_cli.script),
                        policy=np.array(os.path.abspath(args_cli.checkpoint_path)), task=np.array(args_cli.task), **out)
    fell = [lab for lab, ok in zip(labels, out["alive"][:, -1]) if not ok]
    print(f"[gait_symmetry] wrote {args_cli.out}: {E} robots x {n_steps} steps ({total:.0f} s)"
          + (f", fell / reset: {fell}" if fell else ""))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
