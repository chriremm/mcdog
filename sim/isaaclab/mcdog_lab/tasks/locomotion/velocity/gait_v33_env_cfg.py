"""Round v33 (2026-11-26), from v30_smooth = v7.7_1118_smooth (the best policy on the robot): three
fixes of the training itself, no reward weight changed.

1. Foot / base height over the real floor. Since v22 the gait tasks train on contact.uneven_floor()
   (bumps 0..4 / 0..8 mm, pyramid slopes), but the foot-height terms (foot_clearance, swing_apex,
   swing_low_drag, feet_landing_velocity, diagonal_hind_lift / front / backward lift) measured the foot
   against z = 0, and base_height_l2 the base against z = 0. Isaac Lab's random-uniform heightfield only
   goes up (mean 2-4 mm above 0) and the slope tiles start the robots on a raised platform. Now a ray grid
   under the base (``height_scanner``, the scene slot Isaac Lab uses for rough terrain; not observed by
   the policy) gives the floor under every foot (rewards.foot_ground_z) and under the base.
2. Foot slip at the contact point. touchdown_slip and feet_slide used the speed of the foot ball's
   centre, so a foot rolling over its contact point while the shank turns counted as slip
   (~2 cm/s at 2 rad/s, r = 1 cm). Now v_contact = v_centre + omega x (0, 0, -r) (ground.py).
3. The PD sees what the servo bridge sees. The bridge computes the duty from the previous cycle's state
   and the servo's Present_Velocity (20 ms position difference, 0.077 rad/s steps, read over the bus,
   10 ms low-pass) for both kd and the back-EMF compensation; the simulated PD used the true velocity
   (assets/servo_sensing.py, PwmDCMotorCfg.servo_*).

Two bases: V33Fix on v30_smooth (v7.7), V33AirVarFix on v31_airvar (v7.8_1118_airvar, the newest).
Train as a fine-tune (same observations and actions, the checkpoint loads), e.g. from v7.7:
    python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-Gait-PwmV33Fix-v0 --headless \\
        --resume --load_run <v7.7 run dir> --checkpoint <v7.7 model_*.pt>
gait_test numbers on the uneven floor need the same ground reference (rewards.foot_ground_z) to be
comparable; on the flat nominal test nothing changes for fix 1.
"""
from __future__ import annotations

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from mcdog_lab.paths import robot_config

from . import rewards as mcdog_rewards
from .gait_env_cfg import McdogFlatGaitPwmV30SmoothEnvCfg, McdogFlatGaitPwmV31AirVarEnvCfg, _play_v30

FOOT_RADIUS = 0.01          # m, foot collision sphere (fast_env_cfg.FOOT_RADIUS)
GROUND = "height_scanner"   # scene sensor name
GRID_SIZE = (0.44, 0.40)    # m, ray grid under the base: footprint ~0.27 x 0.25 m plus the stride
GRID_RES = 0.02             # m (bump cells are 10-20 cm, heightfield 5 cm)

# fix 3: servo state as the PD sees it (servo_sensing.py)
SERVO_VEL_WINDOW = 0.02            # s, Present_Velocity = position difference over ~20 ms (0.077 rad/s LSB)
SERVO_VEL_QUANT = 0.077            # rad/s
SERVO_VEL_DELAY = (0.0, 0.015)     # s, bus / read timing on top
SERVO_POS_DELAY = 1                # physics steps (5 ms): duty from the previous cycle's reading

_HEIGHT_TERMS = {"foot_clearance", "swing_apex", "swing_low_drag", "feet_landing_velocity", "diagonal_hind_lift"}


def _foot_ground_scanner(cfg):
    """Ray grid under the base, yaw-aligned, against the terrain only. Taken from Isaac Lab's own locomotion
    scene (same alignment / mesh settings for the installed version) with a finer, robot-sized grid."""
    from isaaclab.sensors import patterns
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

    ref = MySceneCfg(num_envs=1, env_spacing=1.0).height_scanner
    cfg.scene.height_scanner = ref.replace(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        pattern_cfg=patterns.GridPatternCfg(resolution=GRID_RES, size=list(GRID_SIZE)),
        update_period=cfg.decimation * cfg.sim.dt,
        debug_vis=False,
    )


def _ground_referenced_rewards(cfg):
    """Fix 1: every foot-height term and base_height measure against the floor under them."""
    ground = SceneEntityCfg(GROUND)
    for name, term in vars(cfg.rewards).items():
        if term is None or not hasattr(term, "func"):
            continue
        fname = getattr(term.func, "__name__", "")
        if fname in _HEIGHT_TERMS:
            term.params["ground_cfg"] = ground
        elif name == "base_height" and fname == "base_height_l2":
            term.params["sensor_cfg"] = ground


def _contact_point_slip(cfg):
    """Fix 2: slip terms on the contact point instead of the foot centre."""
    for term in vars(cfg.rewards).values():
        if term is None or not hasattr(term, "func"):
            continue
        fname = getattr(term.func, "__name__", "")
        if fname == "touchdown_slip":
            term.params["contact_radius"] = FOOT_RADIUS
        elif fname == "feet_slide":    # Isaac Lab's: same term, contact point velocity
            term.func = mcdog_rewards.feet_slide_contact
            term.params["contact_radius"] = FOOT_RADIUS


def _servo_state_pd(cfg):
    """Fix 3: the PD of the PWM actuator sees the bridge's position / velocity."""
    act = cfg.scene.robot.actuators["legs"]
    act.servo_vel_window = SERVO_VEL_WINDOW
    act.servo_vel_quant = SERVO_VEL_QUANT
    act.servo_vel_delay_range = SERVO_VEL_DELAY
    act.servo_vel_filter = float(robot_config()["control"]["pwm"].get("velocity_filter", 0.01))
    act.servo_pos_delay = SERVO_POS_DELAY


def _v33_fixes(cfg):
    if cfg.GROUND_FIX:
        _foot_ground_scanner(cfg)
        _ground_referenced_rewards(cfg)
    if cfg.SLIP_FIX:
        _contact_point_slip(cfg)
    if cfg.SERVO_FIX:
        _servo_state_pd(cfg)


@configclass
class McdogFlatGaitPwmV33FixEnvCfg(McdogFlatGaitPwmV30SmoothEnvCfg):
    """v33 = v30_smooth (v7.7) + fixes 1-3 (module docstring)."""

    GROUND_FIX, SLIP_FIX, SERVO_FIX = True, True, True

    def __post_init__(self):
        super().__post_init__()
        _v33_fixes(self)


@configclass
class McdogFlatGaitPwmV33FixEnvCfg_PLAY(McdogFlatGaitPwmV33FixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)


@configclass
class McdogFlatGaitPwmV33AirVarFixEnvCfg(McdogFlatGaitPwmV31AirVarEnvCfg):
    """v33 on v31_airvar = v7.8_1118_airvar (user 2026-11-26: the newest policy on the robot, newer than
    v7.7): v30_smooth + air_time_variance, plus fixes 1-3. Fine-tune from the v7.8 checkpoint."""

    GROUND_FIX, SLIP_FIX, SERVO_FIX = True, True, True

    def __post_init__(self):
        super().__post_init__()
        _v33_fixes(self)


@configclass
class McdogFlatGaitPwmV33AirVarFixEnvCfg_PLAY(McdogFlatGaitPwmV33AirVarFixEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play_v30(self)
