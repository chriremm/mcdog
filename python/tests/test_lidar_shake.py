import math

import numpy as np
import pytest

from mcdog import lidar_shake as ls


def quat_rp(roll, pitch, yaw=None):
    """body->world quaternion (w, x, y, z) for ZYX Euler angles in radians, vectorized."""
    yaw = np.zeros_like(roll) if yaw is None else yaw
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (np.cos, np.sin))
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)


def synthetic(secs=20.0, fs=100.0, roll_deg=0.0, pitch_deg=0.0, f=2.0, yaw_wobble_deg=0.0, turn_rate=0.0,
              cmd_from=0.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, secs, 1 / fs)
    t = t + rng.uniform(0, jitter, len(t)) if jitter else t
    w = 2 * math.pi * f
    roll = math.radians(roll_deg) * np.sin(w * t)
    pitch = math.radians(pitch_deg) * np.sin(w * t + 0.7)
    yaw_amp = math.radians(yaw_wobble_deg)
    yaw = turn_rate * t + yaw_amp * np.sin(w * t)
    gz = turn_rate + yaw_amp * w * np.cos(w * t)
    q = quat_rp(roll, pitch, yaw)
    gx = math.radians(roll_deg) * w * np.cos(w * t)
    gy = math.radians(pitch_deg) * w * np.cos(w * t + 0.7)
    vx = np.where(t >= cmd_from, 0.2, 0.0)
    return dict(t=t + 1000.0, qw=q[:, 0], qx=q[:, 1], qy=q[:, 2], qz=q[:, 3], gx=gx, gy=gy, gz=gz,
                ax=np.zeros_like(t), ay=np.zeros_like(t), az=np.full_like(t, 9.81),
                vx=vx, vy=np.zeros_like(t), wz=np.full_like(t, turn_rate))


def test_still_robot_is_green():
    r = ls.analyze(synthetic())
    assert r["verdict"] == "GREEN"
    assert r["tilt"]["p95"] < 0.01 and r["floor"]["pct_in_range"] == 0.0
    assert r["timing"]["rate_hz"] == pytest.approx(100, rel=0.01)


def test_up_vector_matches_tilt():
    q = quat_rp(np.array([math.radians(10)]), np.array([0.0]))
    up = ls.up_in_body(q)[0]
    assert math.degrees(math.acos(up[2])) == pytest.approx(10, abs=1e-6)
    assert up[1] > 0   # rolled right side down: world up leans to body +y


def test_tilt_amplitude_and_gait_frequency():
    r = ls.analyze(synthetic(roll_deg=4.0, f=2.5))
    # a 4 deg sine: p95 of |tilt| is 4*sin(0.95*pi/2) ~ 3.97
    assert r["tilt"]["p95"] == pytest.approx(4 * math.sin(0.95 * math.pi / 2), abs=0.1)
    assert r["roll_pp95_deg"] == pytest.approx(8.0, abs=0.2)
    assert r["spectrum"]["roll_peak_hz"] == pytest.approx(2.5, abs=0.1)
    assert r["checks"]["tilt_p95_deg"]["light"] == "YELLOW"


def test_floor_hit_geometry():
    prm = ls.Params(height=0.2, max_range=4.0)
    r = ls.analyze(synthetic(pitch_deg=5.0), prm)
    limit = math.degrees(math.atan2(0.2, 4.0))
    assert r["floor"]["limit_deg"] == pytest.approx(limit)
    # share of a sine above the limit: 1 - 2/pi*asin(limit/amp)
    expected = 100 * (1 - 2 / math.pi * math.asin(limit / 5.0))
    assert r["floor"]["pct_in_range"] == pytest.approx(expected, abs=2.0)
    dev = r["floor"]["plane_height_dev_p95_cm"]["3m"]
    assert dev == pytest.approx(300 * math.tan(math.radians(r["tilt"]["p95"])), rel=1e-6)
    # higher mount: the floor stays out of range longer
    hi = ls.analyze(synthetic(pitch_deg=5.0), ls.Params(height=0.4, max_range=4.0))
    assert hi["floor"]["pct_in_range"] < r["floor"]["pct_in_range"]


def test_steady_turn_is_not_wobble():
    r = ls.analyze(synthetic(turn_rate=0.6))
    assert r["per_scan"]["yaw_wobble_p95_deg"] < 0.05
    shaky = ls.analyze(synthetic(turn_rate=0.6, yaw_wobble_deg=3.0, f=2.0))
    # 3 deg at 2 Hz, 0.1 s window: |dyaw| up to 2*3*sin(pi*2*0.1) ~ 3.5 deg
    assert 2.5 < shaky["per_scan"]["yaw_wobble_p95_deg"] < 3.7
    assert shaky["per_scan"]["smear_p95_cm"] == pytest.approx(
        300 * math.radians(shaky["per_scan"]["yaw_wobble_p95_deg"]))
    assert shaky["checks"]["yaw_wobble_p95_deg"]["light"] == "YELLOW"


def test_violent_gait_is_red():
    r = ls.analyze(synthetic(roll_deg=8.0, pitch_deg=6.0, yaw_wobble_deg=6.0, f=3.0))
    assert r["verdict"] == "RED"
    assert r["tilt"]["pct_over"]["5deg"] > 30


def test_walking_only_and_skip():
    d = synthetic(secs=20, cmd_from=10.0)
    r = ls.analyze(d, ls.Params(walking_only=True))
    assert r["analyzed_secs"] == pytest.approx(10.0, abs=0.1)
    r = ls.analyze(d, ls.Params(skip=2.0))
    assert r["analyzed_secs"] == pytest.approx(16.0, abs=0.1)
    with pytest.raises(ValueError):
        ls.analyze(synthetic(secs=20, cmd_from=99.0), ls.Params(walking_only=True))


def test_jittered_and_unsorted_stamps(tmp_path):
    d = synthetic(roll_deg=2.0, jitter=0.004)
    rows = np.stack([d[k] for k in ls.COLUMNS], 1)[::-1]   # reversed order, as a worst case
    p = tmp_path / "rec.csv"
    ls.write_csv(p, rows.tolist())
    back = ls.load_csv(p)
    assert set(ls.COLUMNS) <= set(back) and len(back["t"]) == len(rows)
    r = ls.analyze(back)
    assert r["tilt"]["p95"] == pytest.approx(2 * math.sin(0.95 * math.pi / 2), abs=0.15)
    assert r["timing"]["gaps_over_50ms"] == 0


def test_gap_is_reported():
    d = synthetic()
    keep = (d["t"] < 1005) | (d["t"] > 1005.3)
    r = ls.analyze({k: v[keep] for k, v in d.items()})
    assert r["timing"]["max_gap_s"] == pytest.approx(0.3, abs=0.02) and r["timing"]["gaps_over_50ms"] == 1


def test_report_and_cli(tmp_path, capsys):
    d = synthetic(roll_deg=1.0)
    p = tmp_path / "walk.csv"
    ls.write_csv(p, np.stack([d[k] for k in ls.COLUMNS], 1).tolist())
    assert ls.main([str(p), "--height", "0.25", "--scan-hz", "8"]) == 0
    out = capsys.readouterr().out
    assert "VERDICT: GREEN" in out and "25 cm above the floor" in out and "8 Hz scans" in out
