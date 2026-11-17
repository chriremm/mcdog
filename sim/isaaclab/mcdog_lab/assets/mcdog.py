"""Articulation config of mcdog, spawned straight from the description URDF.

Every number comes from config/robot.yaml (actuator model, stand pose) or the
URDF (geometry, masses, limits), so dropping in a new URDF with
tools/import_urdf.py is all it takes to train on the new design.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from ..paths import expand_pose, isaac_urdf_path, joint_names, robot_config
from .actuators import DelayedDCMotorCfg, PwmDCMotorCfg

_cfg = robot_config()
_servo = _cfg["servo"]
_act = _cfg["actuator"]

STAND_POSE = expand_pose(_cfg["poses"]["stand"], joint_names())
PHYSICS_DT = 0.005  # s, Isaac Lab locomotion default


def pwm_actuator_cfg():
    """The servos in PWM mode: the controller of the servo bridge (robot.yaml control.pwm: kp, kd,
    backemf, max_duty) and the joint as fitted in PWM mode (actuator: friction, armature, latency;
    actuator_pwm: the velocity observation lag). docs/sim2real.md#actuator-model-for-pwm-v3."""
    pw, a = _cfg["control"]["pwm"], _act
    latency, spread = float(a["latency"]), float(a.get("latency_spread", 0.0))
    return PwmDCMotorCfg(
        joint_names_expr=[".*_HAA", ".*_HFE", ".*_KFE"],
        saturation_effort=float(_servo["stall_torque"]),
        effort_limit=float(_servo["stall_torque"]),
        velocity_limit=2.0 * float(_servo["max_velocity"]),   # only a cap: the motor model limits the speed
        stiffness=float(pw["kp"]),
        damping=float(pw["kd"]),
        armature=float(a["armature"]),
        friction=float(a["friction"]),
        max_duty=float(pw["max_duty"]),
        backemf=float(pw.get("backemf", 1.0)),
        coulomb=float(a["friction"]),   # the same fit value as the static friction, while moving
        v_max=float(_servo["max_velocity"]),
        min_delay=max(0, round((latency - spread) / PHYSICS_DT)),
        max_delay=max(1, round((latency + spread) / PHYSICS_DT)),
    )


def actuator_cfg(sim_model: str | None = None, max_latency: float | None = None):
    """Actuator config from robot.yaml; ``sim_model`` / ``max_latency`` (s) override the yaml.
    The delayed models draw a command delay in ``latency +- latency_spread`` per episode."""
    sim_model = sim_model or _act.get("sim_model", "dc_motor")
    latency, spread = float(_act["latency"]), float(_act.get("latency_spread", 0.0))
    min_delay = max(0, round((latency - spread) / PHYSICS_DT))
    max_delay = max(1, min_delay, round((max_latency or latency + spread) / PHYSICS_DT))
    common = dict(
        joint_names_expr=[".*_HAA", ".*_HFE", ".*_KFE"],
        effort_limit=float(_servo["stall_torque"]),
        velocity_limit=float(_servo["max_velocity"]),
        stiffness=float(_act["stiffness"]),
        damping=float(_act["damping"]),
        armature=float(_act["armature"]),
        friction=float(_act["friction"]),
    )
    if sim_model == "delayed_pd":
        # random command delay, no torque-speed curve
        return DelayedPDActuatorCfg(min_delay=min_delay, max_delay=max_delay, **common)
    if sim_model == "delayed_dc_motor":
        # torque-speed curve and random command delay
        return DelayedDCMotorCfg(saturation_effort=float(_servo["stall_torque"]), min_delay=min_delay,
                                 max_delay=max_delay, **common)
    # STS3215: torque-speed curve of a DC motor, position PD like the servo's internal loop
    return DCMotorCfg(saturation_effort=float(_servo["stall_torque"]), **common)


MCDOG_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(isaac_urdf_path()),
        fix_base=False,
        merge_fixed_joints=False,  # keep the *_foot bodies for contact sensing
        make_instanceable=True,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # leg-vs-leg contacts are possible with this design; enable once the
            # collision primitives of the final CAD are checked for overlaps at q=0
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.18),  # stand height ~0.158 m (base_link origin = tray bottom)
        joint_pos=STAND_POSE,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={"legs": actuator_cfg()},
)
"""mcdog with 12 STS3215 (12 V) position servos."""
