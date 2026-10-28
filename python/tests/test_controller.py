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
