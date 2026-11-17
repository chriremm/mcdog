"""Left-right symmetry for rsl_rl's symmetry augmentation / mirror loss (Mittal et al. 2024).

User 2026-11-08: v5_lift2 learned to hold ONE hind leg (LH) up for good and walk on three legs. A
mirrored policy cannot prefer one side: the mirror of "LH up" is "RH up", and the policy must answer
mirrored states with mirrored actions.

Only left-right: front and back of mcdog differ (CoM forward, front hip mass), so a front-back mirror
would be wrong. mcdog.urdf: every HAA axis is +x, every HFE / KFE axis +y, the stand pose is the same
for all legs. Mirroring the robot in its x-z plane therefore swaps L <-> R and negates HAA; HFE and
KFE keep their sign. The layout of each observation group is read from the observation manager, the
joint order from the robot and the action term, so the function follows the task configuration."""
from __future__ import annotations

import torch
from tensordict import TensorDict

# per observation term: sign per component under the left-right mirror (y -> -y)
_VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),        # roll and yaw rates flip
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),   # vx, vy, wz
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
_UNCHANGED = ("base_height",)


def _mirror_name(name: str) -> str:
    leg, joint = name.split("_", 1)
    return {"L": "R", "R": "L"}[leg[0]] + leg[1:] + "_" + joint


def _joint_map(names: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.tensor([names.index(_mirror_name(n)) for n in names], device=device)
    sign = torch.tensor([-1.0 if n.endswith("_HAA") else 1.0 for n in names], device=device)
    return perm, sign


def _cache(env):
    c = getattr(env, "_mcdog_symmetry", None)
    if c is not None:
        return c
    dev = env.device
    robot = env.scene["robot"]
    joint_perm, joint_sign = _joint_map(list(robot.joint_names), dev)
    term = env.action_manager.get_term("joint_pos")
    act_names = list(getattr(term, "_joint_names", robot.joint_names))
    act_perm, act_sign = _joint_map(act_names, dev)
    groups = {}
    om = env.observation_manager
    for group in ("policy", "critic"):
        if group not in om.active_terms:
            continue
        ops, start = [], 0
        for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
            n = int(torch.tensor(dims).prod())
            if name in _VECTOR_SIGNS:
                ops.append((start, n, None, torch.tensor(_VECTOR_SIGNS[name], device=dev)))
            elif name in _JOINT_TERMS:
                perm, sign = (act_perm, act_sign) if name == "actions" else (joint_perm, joint_sign)
                if n != len(perm):
                    raise ValueError(f"symmetry: {group}/{name} has {n} values, expected {len(perm)}")
                ops.append((start, n, perm, sign))
            elif name not in _UNCHANGED:
                raise ValueError(f"symmetry: no left-right rule for observation term {group}/{name}")
            start += n
        groups[group] = ops
    c = {"groups": groups, "act_perm": act_perm, "act_sign": act_sign}
    env._mcdog_symmetry = c
    return c


def _mirror_obs(x: torch.Tensor, ops) -> torch.Tensor:
    y = x.clone()
    for start, n, perm, sign in ops:
        part = x[:, start:start + n]
        y[:, start:start + n] = (part if perm is None else part[:, perm]) * sign
    return y


@torch.no_grad()
def mirror_left_right(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """[original, left-right mirrored] for rsl_rl (RslRlSymmetryCfg.data_augmentation_func)."""
    env = env.unwrapped
    c = _cache(env)
    obs_aug = actions_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group, ops in c["groups"].items():
            if group in obs.keys():
                obs_aug[group][:b] = obs[group]
                obs_aug[group][b:] = _mirror_obs(obs[group], ops)
    if actions is not None:
        actions_aug = torch.cat([actions, actions[:, c["act_perm"]] * c["act_sign"]], dim=0)
    return obs_aug, actions_aug
