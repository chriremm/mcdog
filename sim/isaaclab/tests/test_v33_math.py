"""Isaac Lab-free tests of the v33 helpers (ground.py, servo_sensing.py): plain torch + pytest.

    pytest sim/isaaclab/tests
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1] / "mcdog_lab"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ground = _load("mcdog_ground", "tasks/locomotion/velocity/ground.py")
sensing = _load("mcdog_servo_sensing", "assets/servo_sensing.py")


def _grid(z_fn, n=21, size=0.4):
    xs = torch.linspace(-size / 2, size / 2, n)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack((gx, gy, z_fn(gx, gy)), dim=-1).reshape(1, -1, 3)


def test_nearest_ground_z_follows_the_floor():
    hits = _grid(lambda x, y: 0.05 * x + 0.004)          # 5 % slope, raised 4 mm
    pts = torch.tensor([[[0.10, 0.0], [-0.12, 0.05], [0.0, 0.0]]])
    z = ground.nearest_ground_z(hits, pts)
    expect = 0.05 * pts[..., 0] + 0.004
    assert torch.allclose(z, expect, atol=0.05 * 0.01 + 1e-6)   # within one 2 cm cell of the slope


def test_nearest_ground_z_skips_misses_and_defaults():
    hits = _grid(lambda x, y: torch.full_like(x, 0.01))
    hits[0, :200] = float("inf")
    z = ground.nearest_ground_z(hits, torch.zeros(1, 2, 2))
    assert torch.allclose(z, torch.full((1, 2), 0.01))
    none = torch.full((2, 5, 3), float("inf"))
    assert torch.equal(ground.nearest_ground_z(none, torch.zeros(2, 4, 2), default=-1.0), torch.full((2, 4), -1.0))


def test_contact_point_velocity_of_a_rolling_ball_is_zero():
    r, v = 0.01, 0.03
    lin = torch.tensor([[v, 0.0, 0.0], [0.0, v, 0.0]])
    ang = torch.tensor([[0.0, v / r, 0.0], [-v / r, 0.0, 0.0]])   # rolling along +x and along +y
    assert torch.allclose(ground.contact_point_vel_xy(lin, ang, r), torch.zeros(2, 2), atol=1e-7)
    # sliding without turning: the contact point moves with the centre; radius 0 = old behaviour
    assert torch.allclose(ground.contact_point_vel_xy(lin, torch.zeros_like(ang), r), lin[:, :2])
    assert torch.equal(ground.contact_point_vel_xy(lin, ang, 0.0), lin[:, :2])


def test_servo_velocity_is_quantised_windowed_and_lags():
    dt = 0.005
    s = sensing.ServoStateSensor(1, 1, dt, window=0.02, quant=0.077, delay_range=(0.01, 0.01),
                                 filter_tau=0.01, pos_delay=1)
    s.reset()
    w = 1.0
    out = []
    for k in range(200):
        q = torch.tensor([[w * max(0.0, k - 20) * dt]])        # starts moving at step 20
        qc, v = s.update(q)
        out.append((q.item(), qc.item(), v.item()))
    assert abs(out[-1][2] - round(w / 0.077) * 0.077) < 1e-5     # settles on a 0.077 step
    assert abs(out[-1][1] - (out[-1][0] - w * dt)) < 1e-6        # position one cycle old
    # lag to half the final value: window/2 + delay + filter ~ 10 + 10 + 7 ms -> 4-8 steps after the start
    half = next(k for k, o in enumerate(out) if o[2] >= 0.5 * out[-1][2])
    assert 20 + 3 <= half <= 20 + 9


def test_servo_sensor_reset_starts_at_rest():
    s = sensing.ServoStateSensor(3, 2, 0.005, window=0.02, delay_range=(0.0, 0.015), device="cpu")
    s.reset()
    q0 = torch.tensor([[0.3, -1.4]] * 3)
    qc, v = s.update(q0)
    assert torch.equal(qc, q0) and torch.count_nonzero(v) == 0
    assert int(s.delay.min()) >= 0 and int(s.delay.max()) <= 3
    s.reset(torch.tensor([1]))
    assert bool(s.fresh[1]) and not bool(s.fresh[0])
