import math

import numpy as np

from mcdog import gait_symmetry as gs


def _trot(n=1500, dt=0.01, period=0.9, vx=0.2, bias=None):
    """A synthetic, perfectly symmetric trot: diagonal pairs in anti-phase, the robot drives
    straight along x. ``bias``: encoder offsets (rad) by joint name."""
    t = np.arange(n) * dt
    q = np.zeros((n, 12))
    phase = {"LF": 0.0, "RH": 0.0, "RF": 0.5, "LH": 0.5}
    for i, leg in enumerate(gs.LEGS):
        ph = 2 * np.pi * (t / period - phase[leg])
        swing = np.clip(np.sin(ph), 0, None)            # half the cycle in the air
        q[:, 3 * i + 1] = 0.7 + 0.15 * np.cos(ph)       # HFE swings fore / aft
        q[:, 3 * i + 2] = -1.4 - 0.4 * swing            # KFE folds in the swing
    for name, b in (bias or {}).items():
        q[:, gs.JOINTS.index(name)] += b
    R = np.repeat(np.eye(3)[None], n, 0)
    cmd = np.tile([vx, 0.0, 0.0], (n, 1))
    cmd[:100] = 0.0
    pos = np.c_[np.cumsum(cmd[:, 0]) * dt, np.zeros(n)]
    return gs.GaitData(t, q, q.copy(), R, cmd, np.ones(n, bool), pos=pos, pos_is_truth=True, label="synthetic")


def test_segments_and_symmetric_trot():
    d = _trot()
    segs = gs.segments(d)
    assert len(segs) == 1 and abs(segs[0].cmd[0] - 0.2) < 1e-9
    m = gs.gait_metrics(d, segs[0], "kinematic")
    assert abs(m["period_s"] - 0.9) < 0.05
    assert abs(m["body"]["yaw_per_m"]) < 1e-6 and abs(m["body"]["lateral_m"]) < 1e-9
    for leg in gs.LEGS:
        assert 0.4 < m["legs"][leg]["duty"] < 0.65, (leg, m["legs"][leg]["duty"])
    assert abs(((m["legs"]["RH"]["phase"] + 0.5) % 1) - 0.5) < 0.05     # diagonal partner in phase
    assert abs(m["legs"]["RF"]["phase"] - 0.5) < 0.05
    a = gs.asymmetry(m)
    for k in ("stroke_mm LF-RF", "stroke_mm LH-RH", "duty LF-RF", "q_deg LF_HFE-RF_HFEm", "q_deg LF_HAA-RF_HAAm"):
        assert abs(a[k]) < 1.0, (k, a[k])


def test_debounce():
    c = np.array([[0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0]], bool).T
    out = gs.debounce(c, 2)[:, 0]
    assert out.tolist() == [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_stand_check_level_and_offset():
    d = _trot(n=600, vx=0.0)
    d.q[:] = np.tile([0.0, 0.7, -1.4], 4)
    st = gs.stand_check(d)
    assert abs(st["twist_mm"]) < 1e-6 and abs(st["imu_minus_kin_roll_deg"]) < 1e-6
    # an encoder that reads 3 deg too much on LF_KFE: the kinematics put that foot elsewhere
    d.q[:, gs.JOINTS.index("LF_KFE")] += math.radians(3)
    st = gs.stand_check(d)
    assert abs(st["foot_z_gravity_mm"]["LF"]) > 1.0
    assert abs(st["twist_mm"]) > 0.3


def test_quat_and_euler():
    yaw = 0.3
    q = np.array([[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]])
    y, r, p = gs.yaw_roll_pitch(gs.quat_wxyz_to_R(q))
    assert abs(y[0] - yaw) < 1e-9 and abs(r[0]) < 1e-9 and abs(p[0]) < 1e-9
