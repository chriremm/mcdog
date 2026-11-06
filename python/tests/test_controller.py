import math

import numpy as np

from mcdog.config import load_config
from mcdog.controller import Controller, Mode
from mcdog.policy import DeploySpec, ObsTerm, RobotObservation


def make(policy=True):
    cfg = load_config()
    names = cfg.joint_names
    spec = DeploySpec(names, np.array([cfg.pose("stand")[n] for n in names], dtype=np.float32), 0.25,
                      [ObsTerm("projected_gravity", 3), ObsTerm("joint_pos", 12), ObsTerm("actions", 12)], 0.02)
    pol = (lambda x: np.zeros(12)) if policy else None
    return cfg, Controller(cfg, spec, pol)


def obs(cfg, q=None, R=None):
    q = q or dict.fromkeys(cfg.joint_names, 0.0)
    return RobotObservation(np.zeros(3), np.eye(3) if R is None else R, q, dict.fromkeys(cfg.joint_names, 0.0),
                            np.zeros(3))


def run(ctrl, cfg, t0, t1, **kw):
    """Step from t0 to t1; returns the last output that carried targets or a torque request."""
    out = None
    t = t0
    while t < t1:
        o = ctrl.step(t, obs(cfg, **kw))
        if o.targets is not None or o.torque is not None:
            out = o
        t += 0.02
    return out


def test_stand_walk_sit_cycle():
    cfg, c = make()
    assert c.request("walk")[0] is False  # must stand first
    assert c.request("stand")[0]
    first = c.step(0.0, obs(cfg))
    assert first.torque is True and c.mode == Mode.STANDING_UP
    out = run(c, cfg, 0.02, 3.2)
    assert c.mode == Mode.STAND
    assert np.allclose([out.targets[n] for n in cfg.joint_names], [cfg.pose("stand")[n] for n in cfg.joint_names])
    assert c.request("walk")[0]
    out = c.step(3.3, obs(cfg, q=cfg.pose("stand")))
    assert c.mode == Mode.WALK and out.targets is not None
    assert c.request("sit")[0]
    out = run(c, cfg, 3.4, 5.5)
    assert c.mode == Mode.IDLE and out.torque is False


def test_fall_detection_turns_torque_off():
    cfg, c = make()
    c.request("stand")
    run(c, cfg, 0.0, 3.2)
    c.request("walk")
    a = math.radians(80)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    out = c.step(3.3, obs(cfg, R=R))
    assert c.mode == Mode.FALLEN and out.torque is False


def test_walk_needs_policy():
    cfg, c = make(policy=False)
    c.request("stand")
    run(c, cfg, 0.0, 3.2)
    ok, msg = c.request("walk")
    assert not ok and "policy" in msg


# ----------------------------------------------------------------------------- recovery
def make_recovery():
    cfg = load_config()
    names = cfg.joint_names
    stand = np.array([cfg.pose("stand")[n] for n in names], dtype=np.float32)
    walk = DeploySpec(names, stand, 0.25, [ObsTerm("projected_gravity", 3), ObsTerm("joint_pos", 12),
                                           ObsTerm("actions", 12)], 0.02)
    rec = DeploySpec(names, stand, 0.5, [ObsTerm("base_ang_vel", 3), ObsTerm("projected_gravity", 3),
                                         ObsTerm("joint_pos", 12), ObsTerm("actions", 12)], 0.02, action_clip=10.0)
    zero = lambda x: np.zeros(12)  # noqa: E731
    return cfg, Controller(cfg, walk, zero, recovery_spec=rec, recovery_policy=zero, recover_timeout=3.0)


def roll(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def test_fall_while_walking_starts_recovery_and_hands_back():
    cfg, c = make_recovery()
    c.request("stand")
    run(c, cfg, 0.0, 3.2)
    c.request("walk")
    out = c.step(3.3, obs(cfg, R=roll(math.radians(80))))
    assert c.mode == Mode.RECOVER and out.torque is None and out.targets is not None  # torque stays on
    run(c, cfg, 3.32, 4.0, q=cfg.pose("stand"), R=roll(math.radians(60)))  # still tilted: keeps recovering
    assert c.mode == Mode.RECOVER
    run(c, cfg, 4.0, 5.5, q=cfg.pose("stand"))  # upright in the stand pose for > recover_hold
    assert c.mode == Mode.STAND
    assert c.request("walk")[0]


def test_recovery_gives_up_on_the_back():
    cfg, c = make_recovery()
    c.request("recover")
    first = c.step(0.0, obs(cfg, R=roll(math.pi)))
    assert c.mode == Mode.RECOVER and first.torque is True
    out = run(c, cfg, 0.02, 3.5, R=roll(math.pi))
    assert c.mode == Mode.FALLEN and out.torque is False


def test_stand_while_lying_tilted_uses_recovery():
    cfg, c = make_recovery()
    c.request("stand")
    out = c.step(0.0, obs(cfg, R=roll(math.radians(90))))
    assert c.mode == Mode.RECOVER and out.torque is True
    cfg, c = make_recovery()
    c.request("stand")
    c.step(0.0, obs(cfg))  # upright on the belly: the scripted stand-up ramp as before
    assert c.mode == Mode.STANDING_UP


def test_recover_needs_recovery_policy():
    cfg, c = make()
    ok, msg = c.request("recover")
    assert not ok and "recovery" in msg


# ----------------------------------------------------------------------------- fallback policy (no IMU)
def make_fallback():
    cfg = load_config()
    names = cfg.joint_names
    stand = np.array([cfg.pose("stand")[n] for n in names], dtype=np.float32)
    main = DeploySpec(names, stand, 0.25, [ObsTerm("projected_gravity", 3), ObsTerm("joint_pos", 12),
                                           ObsTerm("actions", 12)], 0.02)
    noimu = DeploySpec(names, stand, 0.25, [ObsTerm("joint_pos", 12), ObsTerm("actions", 12)], 0.02)
    seen = []
    main_pol = lambda x: (seen.append(("main", len(x))), np.full(12, 0.4))[1]  # noqa: E731
    fb_pol = lambda x: (seen.append(("fallback", len(x))), np.full(12, 0.4))[1]  # noqa: E731
    return cfg, Controller(cfg, main, main_pol, fallback_spec=noimu, fallback_policy=fb_pol), seen


def test_fallback_switches_mid_walk_and_back():
    cfg, c, seen = make_fallback()
    assert c.has_fallback and not c.using_fallback
    c.request("stand")
    run(c, cfg, 0.0, 4.0)
    assert c.request("walk")[0]
    run(c, cfg, 4.0, 4.5)
    assert seen[-1] == ("main", 27)
    last = np.array(c.obs_builder.last_action)
    assert c.set_fallback(True) and c.using_fallback and not c.set_fallback(True)
    assert np.allclose(c.obs_builder.last_action, last)          # carries over, no jump in the targets
    run(c, cfg, 4.5, 5.0)
    assert c.mode == Mode.WALK and seen[-1] == ("fallback", 24)  # keeps walking, without IMU inputs
    assert c.set_fallback(False) and not c.using_fallback
    run(c, cfg, 5.0, 5.2)
    assert seen[-1] == ("main", 27)


def test_no_fallback_policy_no_switch():
    cfg, c = make()
    assert not c.has_fallback and not c.set_fallback(True) and not c.using_fallback
