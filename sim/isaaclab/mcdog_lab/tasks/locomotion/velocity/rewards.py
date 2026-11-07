"""mcdog-specific reward terms (the rest comes from Isaac Lab's locomotion mdp)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_power(env: ManagerBasedRLEnv,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """Mechanical power of the joints, sum of |torque * joint velocity| (W).

    Penalises the servo work itself: torque the servos hold without moving is free (that is
    what dof_torques_l2 is for), fast motion against a load is expensive."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(tau * qd), dim=1)


def joint_vel_over_limit(env: ManagerBasedRLEnv, limit: float, soft_ratio: float = 0.9,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Sum over joints of how far |joint velocity| exceeds ``soft_ratio * limit`` (rad/s).

    The DC motor model only stops producing torque above the servo's no-load speed, so a
    swinging leg can still overshoot it in simulation; a geared STS3215 cannot."""
    asset = env.scene[asset_cfg.name]
    qd = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.sum(torch.clamp(qd - soft_ratio * limit, min=0.0), dim=1)


def foot_clearance(env: ManagerBasedRLEnv, target_height: float, foot_radius: float = 0.01,
                   tanh_mult: float = 2.0, two_sided: bool = False,
                   sensor_cfg: SceneEntityCfg | None = None,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """Sum over the feet of how far a SWINGING foot stays below ``target_height`` (m, gap
    between the foot ball and the ground), weighted by tanh(tanh_mult * horizontal foot speed)
    so feet on the ground do not count. Flat ground only: the ground is the plane z = 0.

    feet_air_time only rewards how LONG a foot is in the air, not how HIGH: the real robot
    dragged its feet and caught the floor.

    With ``sensor_cfg`` (contact sensor, same feet in the same order as ``asset_cfg``) a foot
    counts while it has no ground contact instead: g1 (2026-11-06) dodged the speed weighting
    by moving the feet slowly and shuffled with ~1 cm apex."""
    asset = env.scene[asset_cfg.name]
    gap = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - foot_radius
    speed = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    err = torch.abs(gap - target_height) if two_sided else torch.clamp(target_height - gap, min=0.0)
    if sensor_cfg is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        swing = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) < 1.0
        return torch.sum(err * swing, dim=1)
    return torch.sum(err * torch.tanh(tanh_mult * speed), dim=1)


def trot(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity",
         threshold: float = 1.0, min_command: float = 0.05) -> torch.Tensor:
    """Trot pattern from the foot contacts, 0..1, only while a motion is commanded.

    ``sensor_cfg.body_names`` must list the feet in the order LF, RF, LH, RH (preserve_order).
    1/3 each: LF and RH in the same contact state, RF and LH in the same state, and the two
    diagonals in opposite states (one pair swings while the other stands)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) > threshold
    lf, rf, lh, rh = contact.unbind(dim=1)
    score = ((lf == rh).float() + (rf == lh).float() + (lf != rf).float()) / 3.0
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > min_command
    return score * moving


def stand_still(env: ManagerBasedRLEnv, command_name: str, threshold: float = 0.1,
                max_base_speed: float | None = None,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """L1 distance of the joints from the default pose, only while the velocity
    command is (almost) zero. Stops the policy from trotting in place at rest.

    With ``max_base_speed`` the penalty is also off while the base moves faster than
    that (m/s, horizontal), e.g. right after a push, so recovery steps are not punished."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    dev = torch.sum(torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids]
                              - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
    idle = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < threshold
    if max_base_speed is not None:
        idle &= torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1) < max_base_speed
    return dev * idle


# ------------------------------------------------------------------------------ recovery
def _upright(asset) -> torch.Tensor:
    """0 lying on the back, 0.5 on the side, 1 upright (from the gravity direction in the base)."""
    return 0.5 * (1.0 - asset.data.projected_gravity_b[:, 2])


def upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Uprightness in [0, 1]: rolling off the back towards the feet is rewarded all the way."""
    return _upright(env.scene[asset_cfg.name])


def base_height_upright(env: ManagerBasedRLEnv, target_height: float, std: float = 0.04,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """exp(-((h - target) / std)^2), only counted as far as the robot is upright."""
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.square((h - target_height) / std)) * torch.square(_upright(asset))


def stand_pose_upright(env: ManagerBasedRLEnv, std: float = 1.0,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """exp(-sum|q - q_stand| / std) once upright: end in the pose the walking policy starts from."""
    asset = env.scene[asset_cfg.name]
    dev = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.exp(-dev / std) * torch.square(_upright(asset))


def still_when_up(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Base and joint motion once upright (penalty): stand still after getting up."""
    asset = env.scene[asset_cfg.name]
    motion = (torch.sum(torch.square(asset.data.root_lin_vel_b), dim=1)
              + 0.1 * torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1)
              + 0.01 * torch.sum(torch.square(asset.data.joint_vel), dim=1))
    return motion * (_upright(asset) > 0.95)


def on_back(env: ManagerBasedRLEnv, threshold: float = 0.5,
            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008 (Isaac Lab idiom)
    """1 while lying on the back (gravity z in the base frame above ``threshold``), else 0.

    The recovery policy cannot get up from the back yet, and every failed attempt from the side
    ended there: make tipping over backwards clearly worse than staying on the side."""
    return (env.scene[asset_cfg.name].data.projected_gravity_b[:, 2] > threshold).float()


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, ratio: float = 2.0) -> torch.Tensor:
    """Number of feet that hit something mostly sideways: horizontal contact force above
    ``ratio`` x vertical. A toe catching the floor in the swing (real robot, 2026-11-06:
    the leg caught the ground and folded back) shows up exactly like this."""
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.sum(torch.norm(f[..., :2], dim=-1) > ratio * torch.abs(f[..., 2]) + 0.5, dim=1).float()


def swing_apex(env: ManagerBasedRLEnv, target_height: float, sensor_cfg: SceneEntityCfg,
               asset_cfg: SceneEntityCfg, foot_radius: float = 0.01, threshold: float = 1.0,
               positive: bool = False) -> torch.Tensor:
    """Per touchdown: how far the highest point of the swing that just ended stayed below
    ``target_height`` (m, foot ball gap above the plane z = 0). Sum over the feet that land.

    Lifting the foot costs nothing, only a step that stayed too low does. g2 (penalty for every
    foot without contact) simply stopped stepping, g1 (speed weighted) shuffled at ~1 cm.
    ``sensor_cfg`` and ``asset_cfg`` must list the same feet in the same order (preserve_order).

    ``positive``: instead reward min(apex, target) / target per touchdown (use a positive weight).
    g5 (penalty -100) stopped stepping as well: any penalty per step makes not stepping cheapest,
    a reward per step makes stepping pay and high steps pay more."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    gap = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - foot_radius
    contact = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) > threshold
    state = getattr(env, "_mcdog_swing_apex", None)
    if state is None or state[0].shape != gap.shape:
        state = (torch.zeros_like(gap), torch.ones_like(contact))
    apex, prev_contact = state
    apex = torch.where(contact, apex, torch.maximum(apex, gap))
    land = contact & ~prev_contact
    if positive:
        err = torch.clamp(apex, min=0.0, max=target_height) / target_height * land
    else:
        err = torch.clamp(target_height - apex, min=0.0) * land
    apex = torch.where(contact, torch.zeros_like(apex), apex)
    # a reset environment starts standing: no fake landing on its first step
    reset = env.episode_length_buf <= 1
    err[reset] = 0.0
    apex[reset] = 0.0
    env._mcdog_swing_apex = (apex, contact | reset.unsqueeze(1))
    return torch.sum(err, dim=1)
