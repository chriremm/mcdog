"""Leg odometry on a synthetic trot: feet planted in the world, body walking / turning / tilting."""
import math

import numpy as np
import pytest

from mcdog.dynamics import leg_geometry, leg_ik, load_model
from mcdog.dynamics.rotations import C_x, C_y, C_z
from mcdog.odometry import LEGS, Calibration, LegOdometry, kabsch_angle


@pytest.fixture(scope="module")
def model():
    return load_model()


def trot(model, v=(0.2, 0.0), wz=0.0, seconds=4.0, rate=100.0, step_hz=2.5, lift=0.025, tilt=0.0,
         height=0.15, imu=True, slip=0.0):
    """Joint angles and IMU orientations of a robot trotting on flat ground (ideal contacts).

    Diagonal pairs swap every half period; a stance foot stays where it is in the world (``slip``:
    it slides back by that fraction of the body motion), a swing foot goes to its next foothold
    ahead on a sine arc. Returns samples (t, q, R) and the true final pose (x, y, yaw)."""
    geos = {leg: leg_geometry(model, leg) for leg in LEGS}
    nominal = {}
    for leg in LEGS:   # foot under the hip in the stand pose, in the base frame
        g = geos[leg]
        nominal[leg] = np.array([g.B_r_BH[0], g.B_r_BH[1] + g.d_y, -height])
    pairs = {"LF": 0, "RH": 0, "RF": 1, "LH": 1}
    dt = 1.0 / rate
    half = 0.5 / step_hz
    r = np.zeros(2)
    psi = 0.0
    feet_w = {leg: np.append(nominal[leg][:2], 0.0) for leg in LEGS}
    swing_from = dict(feet_w)
    out = []
    n = int(seconds * rate)
    for k in range(n + 1):
        t = k * dt
        phase = int(t / half)
        s = (t - phase * half) / half            # 0..1 within the half period
        roll = tilt * math.sin(2 * math.pi * step_hz * t)
        pitch = 0.5 * tilt * math.cos(2 * math.pi * step_hz * t)
        R = C_z(psi) @ C_y(pitch) @ C_x(roll)
        q = {}
        for leg in LEGS:
            swing = pairs[leg] == phase % 2
            if swing:
                # next foothold: where the nominal foot will be half a period after landing
                fut_psi = psi + wz * (1 - s) * half + wz * half / 2
                fut_r = r + C_z(psi)[:2, :2] @ np.array(v) * ((1 - s) * half + half / 2)
                target = np.append(fut_r + C_z(fut_psi)[:2, :2] @ nominal[leg][:2], 0.0)
                start = swing_from[leg]
                foot = start + (target - start) * s
                foot[2] = lift * math.sin(math.pi * s)
                feet_w[leg] = foot
            else:
                swing_from[leg] = feet_w[leg].copy()
                swing_from[leg][2] = 0.0
                feet_w[leg] = swing_from[leg]
            p_W = feet_w[leg] - np.array([r[0], r[1], height])
            p_B = R.T @ p_W
            q.update(zip((f"{leg}_HAA", f"{leg}_HFE", f"{leg}_KFE"), leg_ik(geos[leg], p_B)))
        out.append((t, q, R if imu else None))
        truth = (r[0], r[1], psi)
        # body motion
        step = C_z(psi)[:2, :2] @ np.array(v) * dt
        r = r + step
        psi += wz * dt
        if slip:
            for leg in LEGS:
                if pairs[leg] != phase % 2:
                    feet_w[leg] = feet_w[leg] - np.append(step * slip, 0.0)
    return out, truth


def run(odo, samples, active=True):
    for t, q, R in samples:
        odo.update(t, q, R, active=active)
    return odo


def test_walks_straight(model):
    samples, (x, y, psi) = trot(model, v=(0.2, 0.0))
    odo = run(LegOdometry.from_config(model=model), samples)
    assert x == pytest.approx(0.8, abs=1e-9)
    assert odo.x == pytest.approx(x, rel=0.02) and abs(odo.y) < 0.01 and abs(odo.yaw) < 1e-6
    assert set(odo.state()["stance"]) <= set(LEGS) and len(odo.stance) <= 2


def test_backward_and_sideways(model):
    samples, (x, y, _) = trot(model, v=(-0.15, 0.08))
    odo = run(LegOdometry.from_config(model=model), samples)
    assert odo.x == pytest.approx(x, rel=0.03) and odo.y == pytest.approx(y, rel=0.05)


def test_turn_in_place_imu_and_legs(model):
    samples, (_, _, psi) = trot(model, v=(0.0, 0.0), wz=0.8, seconds=8.0)
    assert psi > 2 * math.pi            # more than a full turn: the yaw is unwrapped
    odo = run(LegOdometry.from_config(model=model), samples)
    assert odo.yaw == pytest.approx(psi, abs=0.01)
    assert odo.legs_yaw == pytest.approx(psi, rel=0.03)        # the feet agree with the IMU
    assert math.hypot(odo.x, odo.y) < 0.03
    no_imu = run(LegOdometry.from_config(model=model), [(t, q, None) for t, q, _ in samples])
    assert no_imu.yaw == pytest.approx(psi, rel=0.03)          # without IMU: heading from the feet


def test_arc_with_body_tilt(model):
    samples, (x, y, psi) = trot(model, v=(0.2, 0.0), wz=0.4, tilt=0.08)
    odo = run(LegOdometry.from_config(model=model), samples)
    assert odo.yaw == pytest.approx(psi, abs=1e-6)
    assert math.hypot(odo.x - x, odo.y - y) < 0.03 * math.hypot(x, y)


def test_low_swing_still_finds_the_stance_pair(model):
    samples, (x, _, _) = trot(model, v=(0.2, 0.0), lift=0.006)   # swing feet only 6 mm up
    odo = run(LegOdometry.from_config(model=model), samples)
    assert odo.x == pytest.approx(x, rel=0.05)


def test_calibration_scales_and_slip_is_what_it_corrects(model):
    samples, (x, _, _) = trot(model, v=(0.2, 0.0), slip=0.1)    # feet slide back: legs overestimate
    odo = run(LegOdometry.from_config(model=model), samples)
    assert odo.x > x * 1.05
    factor = 1.0 * x / odo.x                                   # = factor_in_use * measured / estimated
    odo2 = run(LegOdometry.from_config(model=model, calibration=Calibration(forward=factor)), samples)
    assert odo2.x == pytest.approx(x, rel=0.005)


def test_only_integrates_while_active_and_resets(model):
    samples, _ = trot(model, v=(0.2, 0.0), seconds=1.0)
    odo = run(LegOdometry.from_config(model=model), samples, active=False)
    assert odo.x == 0 and odo.y == 0 and not odo.state()["active"]
    run(odo, samples)
    assert odo.x > 0.15
    odo.reset()
    assert odo.state()["x"] == 0 and odo.state()["cmd"] == {"x": 0.0, "y": 0.0}


def test_cmd_source_and_comparison(model):
    samples, _ = trot(model, v=(0.2, 0.0), seconds=2.0)
    odo = LegOdometry.from_config(model=model, source="cmd")
    for t, q, R in samples:
        odo.update(t, q, R, cmd=(0.1, 0.0, 0.0))
    assert odo.x == pytest.approx(0.2, abs=0.002) and odo.cmd_x == pytest.approx(0.2, abs=0.002)


def test_calibration_validation():
    c = Calibration.from_dict({"forward": 0.9})
    assert c.to_dict() == {"forward": 0.9, "lateral": 1.0, "yaw": 1.0}
    with pytest.raises(ValueError):
        c.updated({"forward": 0})
    with pytest.raises(ValueError):
        c.updated({"speed": 1})


def test_kabsch_angle():
    a = np.array([[0.1, 0.05], [-0.1, -0.05], [0.1, -0.05]])
    b = a @ np.array([[math.cos(0.2), -math.sin(0.2)], [math.sin(0.2), math.cos(0.2)]]).T + 0.3
    assert kabsch_angle(a, b) == pytest.approx(0.2)


def test_calibration_file_overrides_config(tmp_path, monkeypatch):
    from mcdog.odometry import load_calibration, save_calibration

    monkeypatch.setenv("MCDOG_ODOMETRY", str(tmp_path / "odo.yaml"))
    raw = {"odometry": {"calibration": {"forward": 0.95}}}
    assert load_calibration(raw).forward == 0.95                  # no file yet: config
    save_calibration(Calibration(forward=0.9, yaw=1.02))
    c = load_calibration(raw)
    assert (c.forward, c.lateral, c.yaw) == (0.9, 1.0, 1.02)
