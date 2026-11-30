"""mcdog-specific reward terms (the rest comes from Isaac Lab's locomotion mdp)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from .ground import contact_point_vel_xy, nearest_ground_z

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ------------------------------------------------------------------ ground under the feet (v33, 2026-11-26)
def foot_ground_z(env: ManagerBasedRLEnv, ground_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Floor height (world z) under each foot of ``asset_cfg``: the nearest hit of the ray-caster
    ``ground_cfg`` (a grid under the base, gait_v33_env_cfg._foot_ground_scanner). Cached per env step and
    set of feet, several reward terms ask for it."""
    ids = asset_cfg.body_ids
    key = (int(env.common_step_counter), "all" if isinstance(ids, slice) else tuple(int(i) for i in ids))
    cache = getattr(env, "_mcdog_ground_cache", None)
    if cache is not None and key in cache:
        return cache[key]
    if cache is None or any(k[0] != key[0] for k in cache):
        cache = {}
    hits = env.scene.sensors[ground_cfg.name].data.ray_hits_w
    feet_xy = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, :2]
    z = nearest_ground_z(hits, feet_xy, default=0.0)
    cache[key] = z
    env._mcdog_ground_cache = cache
    return z


def _foot_gap(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, foot_radius: float,
              ground_cfg: SceneEntityCfg | None) -> torch.Tensor:
    """Gap between the foot ball and the floor (m): against the plane z = 0 (``ground_cfg`` None, every
    round up to v32) or against the floor under the foot (v33)."""
    z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2] - foot_radius
    if ground_cfg is None:
        return z
    return z - foot_ground_z(env, ground_cfg, asset_cfg)


def _foot_slip_vel_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, contact_radius: float) -> torch.Tensor:
    """Horizontal foot velocity: of the ball centre (``contact_radius`` 0, up to v32) or of its contact point
    (v33: rolling over the contact point is not slip)."""
    data = env.scene[asset_cfg.name].data
    return contact_point_vel_xy(data.body_lin_vel_w[:, asset_cfg.body_ids, :],
                                data.body_ang_vel_w[:, asset_cfg.body_ids, :], contact_radius)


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
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008 (Isaac Lab idiom)
                   ground_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Sum over the feet of how far a SWINGING foot stays below ``target_height`` (m, gap
    between the foot ball and the ground), weighted by tanh(tanh_mult * horizontal foot speed)
    so feet on the ground do not count. Flat ground only: the ground is the plane z = 0.

    feet_air_time only rewards how LONG a foot is in the air, not how HIGH: the real robot
    dragged its feet and caught the floor.

    With ``sensor_cfg`` (contact sensor, same feet in the same order as ``asset_cfg``) a foot
    counts while it has no ground contact instead: g1 (2026-11-06) dodged the speed weighting
    by moving the feet slowly and shuffled with ~1 cm apex."""
    asset = env.scene[asset_cfg.name]
    gap = _foot_gap(env, asset_cfg, foot_radius, ground_cfg)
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
               positive: bool = False, ground_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Per touchdown: how far the highest point of the swing that just ended stayed below
    ``target_height`` (m, foot ball gap above the plane z = 0). Sum over the feet that land.

    Lifting the foot costs nothing, only a step that stayed too low does. g2 (penalty for every
    foot without contact) simply stopped stepping, g1 (speed weighted) shuffled at ~1 cm.
    ``sensor_cfg`` and ``asset_cfg`` must list the same feet in the same order (preserve_order).

    ``positive``: instead reward min(apex, target) / target per touchdown (use a positive weight).
    g5 (penalty -100) stopped stepping as well: any penalty per step makes not stepping cheapest,
    a reward per step makes stepping pay and high steps pay more."""
    sensor = env.scene.sensors[sensor_cfg.name]
    gap = _foot_gap(env, asset_cfg, foot_radius, ground_cfg)
    contact = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) > threshold
    key = f"_mcdog_swing_apex_{'_'.join(map(str, asset_cfg.body_ids))}"  # one state per set of feet
    state = getattr(env, key, None)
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
    setattr(env, key, (apex, contact | reset.unsqueeze(1)))
    return torch.sum(err, dim=1)


# ------------------------------------------------------------------ smooth, long motions (2026-11-07)
def action_smoothness_2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Squared second difference of the actions, sum over joints: ||a_t - 2 a_t-1 + a_t-2||^2.

    action_rate_l2 punishes every change, also a steady sweep; this one only punishes changes of the
    change: kinks, back-and-forth. A long, even motion costs nothing. Zero on the first two steps."""
    a = env.action_manager.action
    state = getattr(env, "_mcdog_action_hist", None)
    if state is None or state[0].shape != a.shape:
        state = (a.clone(), a.clone())
    a1, a2 = state
    fresh = (env.episode_length_buf <= 2).unsqueeze(1)
    d2 = torch.where(fresh, torch.zeros_like(a), a - 2 * a1 + a2)
    env._mcdog_action_hist = (a.clone(), a1.clone())
    return torch.sum(torch.square(d2), dim=1)


def joint_short_reversals(env: ManagerBasedRLEnv, min_interval: float = 0.15, vel_threshold: float = 0.2,
                          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Number of joints that reversed direction less than ``min_interval`` s after their previous
    reversal (|qd| above ``vel_threshold`` rad/s before and after). A walking step reverses each
    joint every ~0.25-0.35 s and is free; twitching (many reversals in a row) is not."""
    qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    state = getattr(env, "_mcdog_rev_state", None)
    if state is None or state[0].shape != qd.shape:
        state = (torch.zeros_like(qd), torch.full_like(qd, 1e3))
    sign_prev, since = state
    sign = torch.where(qd.abs() > vel_threshold, torch.sign(qd), torch.zeros_like(qd))
    rev = (sign != 0) & (sign_prev != 0) & (sign != sign_prev)
    short = rev & (since < min_interval)
    since = torch.where(rev, torch.zeros_like(since), since + env.step_dt)
    sign_prev = torch.where(sign != 0, sign, sign_prev)
    reset = (env.episode_length_buf <= 1).unsqueeze(1)
    since = torch.where(reset, torch.full_like(since, 1e3), since)
    sign_prev = torch.where(reset, torch.zeros_like(sign_prev), sign_prev)
    env._mcdog_rev_state = (sign_prev, since)
    return torch.sum(short.float(), dim=1)


def swing_low_drag(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
                   low_height: float = 0.015, foot_radius: float = 0.01, threshold: float = 1.0,
                   ground_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Feet in the air that move horizontally while still low: sum over the feet of
    |v_xy| * (low_height - gap) / low_height for gap < low_height (gap = foot ball above z = 0).

    A swing should go up first (lift the foot back and up), then forward high, then down: a rounded
    arc. Pushing the foot forward just above the floor is what catches on the real robot (user,
    2026-11-07; p2: 16-29 % of the front swing distance below 1.5 cm). ``sensor_cfg`` and
    ``asset_cfg`` list the same feet in the same order."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    gap = _foot_gap(env, asset_cfg, foot_radius, ground_cfg)
    air = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) < threshold
    v = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    low = torch.clamp((low_height - gap) / low_height, min=0.0, max=1.0)
    return torch.sum(v * low * air, dim=1)


def feet_landing_velocity(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
                          low_height: float = 0.02, foot_radius: float = 0.01, threshold: float = 1.0,
                          ground_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Hard landings: sum over the feet in the air below ``low_height`` of their downward speed
    squared, weighted by how close they are to the floor ((low_height - gap) / low_height).

    User 2026-11-07 on the robot (p4_even): the feet go up and no longer catch, but come down
    hard and rough. A foot should slow down before touchdown and set down gently.
    ``sensor_cfg`` and ``asset_cfg`` list the same feet in the same order."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    gap = _foot_gap(env, asset_cfg, foot_radius, ground_cfg)
    air = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) < threshold
    vz_down = torch.clamp(-asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2], min=0.0)
    near = torch.clamp((low_height - gap) / low_height, min=0.0, max=1.0)
    return torch.sum(torch.square(vz_down) * near * air, dim=1)


def diagonal_hind_lift(env: ManagerBasedRLEnv, target_height: float, sensor_cfg: SceneEntityCfg,
                       asset_cfg: SceneEntityCfg, command_name: str = "base_velocity", foot_radius: float = 0.01,
                       threshold: float = 1.0, min_command: float = 0.05,
                       max_air_time: float | None = None, front: bool = False,
                       track_std: float | None = None, vx_sign: float | None = None,
                       ground_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    """Dense shaping for the hind feet (``front``: for the front feet instead), per step: height of
    each hind foot (capped at ``target_height``,
    0..1) while its DIAGONAL front foot is in the air, only while a motion is commanded.

    v4 (2026-11-08): swing_apex rewards only touchdowns, and a hind foot that never leaves the ground
    never lands, so it gave no gradient: v3_midfast_soft's hind feet stayed at 0.0 cm after 2000 more
    iterations with apex +4/+8. This term pays for every millimetre of lift, but only in trot phase
    (holding one hind leg up while the diagonal front foot stands earns nothing).
    ``max_air_time`` (s): pay a hind foot only during the first part of each swing (needs the contact
    sensor's track_air_time). v5_lift2 (weight 3, no cap) held LH up 5-7 cm all the time, RH 0, and
    stopped walking forward: with the cap, the foot has to land to earn again.
    ``track_std`` (m/s): scale by the tracking kernel exp(-|v_xy* - v_xy|^2 / std^2). User on the robot
    with v9_front (front lift without it): "lifts the feet, but does not get forward" - it stepped high
    in place (0.12 of 0.3 m/s, strides 7.8 cm vs 9.0 cm of v7_sym). With the kernel, lifting only pays
    while the robot walks at the commanded speed.
    ``sensor_cfg`` and ``asset_cfg`` list the feet in the order LF, RF, LH, RH (preserve_order)."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    gap = _foot_gap(env, asset_cfg, foot_radius, ground_cfg)
    air = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) < threshold
    lift = torch.clamp(gap, min=0.0, max=target_height) / target_height
    if max_air_time is not None:
        lift = lift * (sensor.data.current_air_time[:, sensor_cfg.body_ids] < max_air_time)
    # diagonal pairs: LF (0) - RH (3), RF (1) - LH (2)
    if front:   # v9: the front feet dropped to 0.7-1.5 cm in v8 (the user saw them catch walking forward)
        score = lift[:, 0] * air[:, 3] + lift[:, 1] * air[:, 2]
    else:
        score = lift[:, 2] * air[:, 1] + lift[:, 3] * air[:, 0]
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > min_command
    if track_std is not None:
        err = torch.sum(torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
        score = score * torch.exp(-err / track_std**2)
    if vx_sign is not None:   # v18: only while walking forward (+1) or backward (-1)
        moving = moving & (cmd[:, 0] * vx_sign > min_command)
    return score * moving


def knee_fold(env: ManagerBasedRLEnv, max_fold: float,
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*_KFE"])) -> torch.Tensor:  # noqa: B008
    """Knees folded further than ``max_fold`` (rad, a KFE angle; mcdog's knees are negative, the stand
    pose is -1.4): sum over the knees of the squared excess. User 2026-11-08: the v11_mirror gait with the
    knees a bit more stretched. The default pose stays (robot stand-up / sit-down use it); the policy
    holds the straighter knees with its actions."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(torch.clamp(max_fold - q, min=0.0)), dim=1)


def touchdown_slip(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
                   window: float = 0.08, threshold: float = 1.0, contact_radius: float = 0.0) -> torch.Tensor:
    """Feet that still slide right after touchdown: sum over the feet in contact for less than
    ``window`` s of their horizontal speed |v_xy|.

    User 2026-11-09 on the robot with v17_front: the front feet slip when they set down (mostly RF),
    they still move forward at touchdown. Isaac Lab's feet_slide pays the whole stance equally; this
    term targets the first moments of contact, where the foot should already stand still.
    Needs the contact sensor's track_air_time. ``sensor_cfg`` and ``asset_cfg`` list the same feet."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = torch.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1) > threshold
    fresh = contact & (sensor.data.current_contact_time[:, sensor_cfg.body_ids] < window)
    v = torch.norm(_foot_slip_vel_xy(env, asset_cfg, contact_radius), dim=-1)
    return torch.sum(v * fresh, dim=1)


def feet_slide_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008 (Isaac Lab idiom)
                       contact_radius: float = 0.0, threshold: float = 1.0) -> torch.Tensor:
    """Isaac Lab's ``feet_slide`` (sum of |v_xy| of the feet in contact, contact = force above ``threshold``
    in the sensor history), with the velocity of the contact point instead of the foot centre when
    ``contact_radius`` > 0 (v33). With ``contact_radius`` 0 it is exactly ``feet_slide``."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contacts = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > threshold
    v = torch.norm(_foot_slip_vel_xy(env, asset_cfg, contact_radius), dim=-1)
    return torch.sum(v * contacts, dim=1)


def base_lin_acc_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:  # noqa: B008
    """Squared horizontal acceleration of the base (m/s^2)^2. v18: a steadier speed within a stride
    (user idea 2026-11-09, together with the front slip fix): surging forward between steps makes the
    front feet arrive with speed."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.body_lin_acc_w[:, 0, :2]), dim=1)


def air_time_variance(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity",
                      max_time: float = 0.5, min_cmd: float = 0.05) -> torch.Tensor:
    """Variance across the feet of the last air time plus the last contact time (s^2), only while
    commanded to move. v31: user 2026-11-17, the diagonal gait is unperiodic (sets RF, then the other
    two); gait_test period_cv 0.6-0.7 for the front feet forward-diagonal. In an even trot every foot
    has the same swing and stance time. Needs the contact sensor's track_air_time."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air = torch.clamp(sensor.data.last_air_time[:, sensor_cfg.body_ids], max=max_time)
    con = torch.clamp(sensor.data.last_contact_time[:, sensor_cfg.body_ids], max=max_time)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) + 0.3 * torch.abs(cmd[:, 2])) > min_cmd
    return (torch.var(air, dim=1) + torch.var(con, dim=1)) * moving
