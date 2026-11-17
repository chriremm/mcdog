"""mcdog-specific curriculum terms."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def forward_vel_levels(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str = "base_velocity",
                       max_lin_vel_x: float = 1.0, step: float = 0.1, threshold: float = 0.8,
                       min_samples: int = 10000, windows_per_step: int = 1,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """Raise the upper bound of the forward velocity command in stages.

    Only robots commanded close to the current maximum count (vx within ``2 * step`` of it,
    at least 2 s into their episode): whenever the term runs, their forward speed is compared
    to their command. Over one episode length these samples are pooled; if the robots reached
    on average more than ``threshold`` of the commanded speed, the maximum vx grows by
    ``step`` up to ``max_lin_vel_x``.

    ``windows_per_step``: that many good windows in a row are needed for one step (a slow curriculum:
    the gait has time to settle at each speed before the next).

    Returns the current maximum forward velocity command and the speed ratio of the last
    finished window (logged as Curriculum/<term>/max_vx and .../speed_ratio).
    """
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    vx_max = ranges.lin_vel_x[1]
    state = getattr(env, "_mcdog_vel_curriculum", None)
    if state is None:
        state = env._mcdog_vel_curriculum = {"since": env.common_step_counter, "ratio_sum": 0.0, "n": 0,
                                             "last_ratio": 0.0, "last_n": 0, "good": 0}

    # sample all robots, not only the ones being reset: the state at reset was found to be
    # biased (it read ~45 % of the commanded speed while a direct test measured ~96 %)
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    fast = (cmd_vx > max(vx_max - 2 * step, 0.1)) & (env.episode_length_buf > 100)
    if torch.any(fast):
        vx = env.scene[asset_cfg.name].data.root_lin_vel_b[:, 0]
        ratio = torch.clamp(vx[fast] / cmd_vx[fast], 0.0, 1.5)
        state["ratio_sum"] += ratio.sum().item()
        state["n"] += int(fast.sum().item())

    if env.common_step_counter - state["since"] >= env.max_episode_length:
        ratio = state["ratio_sum"] / max(state["n"], 1)
        good = state["n"] >= min_samples and ratio > threshold
        state["good"] = state.get("good", 0) + 1 if good else 0
        if state["good"] >= windows_per_step:
            ranges.lin_vel_x = (ranges.lin_vel_x[0], min(vx_max + step, max_lin_vel_x))
            state["good"] = 0
        state.update(since=env.common_step_counter, ratio_sum=0.0, n=0, last_ratio=ratio, last_n=state["n"])
    return {"max_vx": ranges.lin_vel_x[1], "speed_ratio": state["last_ratio"], "samples": state["last_n"]}


def recovery_levels(env: ManagerBasedRLEnv, env_ids: Sequence[int], max_roll: float = math.pi,
                    max_pitch: float = 0.5 * math.pi, step: float = 0.25, threshold: float = 0.8,
                    min_height: float = 0.12, min_samples: int = 2000,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> dict:  # noqa: B008 (Isaac Lab idiom)
    """Widen the range of start orientations of the recovery task in stages.

    Robots in the last 20 % of their episode count as recovered when upright (gravity within
    ~25 deg of straight down) and with the base above ``min_height``. Pooled over one episode
    length: above ``threshold`` the roll range grows by ``step`` rad (pitch in proportion), up to
    ``max_roll`` (on the back) and ``max_pitch``.
    """
    term = env.event_manager.get_term_cfg("reset_base")
    pose = term.params["pose_range"]
    roll = pose["roll"][1]
    state = getattr(env, "_mcdog_recovery_curriculum", None)
    if state is None:
        state = env._mcdog_recovery_curriculum = {"since": env.common_step_counter, "ok": 0, "n": 0,
                                                  "last_rate": 0.0}
    late = env.episode_length_buf > 0.8 * env.max_episode_length
    if torch.any(late):
        asset = env.scene[asset_cfg.name]
        ok = (asset.data.projected_gravity_b[:, 2] < -0.9) & (asset.data.root_pos_w[:, 2] > min_height)
        state["ok"] += int((ok & late).sum().item())
        state["n"] += int(late.sum().item())
    if env.common_step_counter - state["since"] >= env.max_episode_length:
        rate = state["ok"] / max(state["n"], 1)
        if state["n"] >= min_samples and rate > threshold and roll < max_roll:
            roll = min(roll + step, max_roll)
            pitch = max_pitch * roll / max_roll
            pose["roll"], pose["pitch"] = (-roll, roll), (-pitch, pitch)
        state.update(since=env.common_step_counter, ok=0, n=0, last_rate=rate)
    return {"max_roll": roll, "recovered": state["last_rate"]}
