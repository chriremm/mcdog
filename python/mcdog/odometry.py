"""Leg odometry without a camera: where the robot walked, from the joint encoders and the IMU.

Every sample (``/joint_states``, ~100 Hz) the feet are computed in the base frame (closed-form leg
kinematics, ``mcdog.dynamics.leg_fk``) and rotated by the IMU roll / pitch into the *heading frame*
H (gravity aligned, yawing with the body). Feet that stand on the ground do not move in the world,
so between two samples the body moved by what its stance feet moved backward::

    p_W = r_0 + C_z(psi_0) p_H0 = r_1 + C_z(psi_1) p_H1      (foot fixed in the world)
    r_1 - r_0 = C_z(psi_0) (p_H0 - C_z(dpsi) p_H1)            averaged over the stance feet

Stance feet: the lowest ones in H. A foot counts when it is within ``contact_band`` of the lowest
foot in this and in the previous sample, at most the ``max_stance`` lowest of them (a trot has two
feet down; with a low swing the two lowest are still the stance pair). There is always at least one,
so no sample is lost at touch-down.

Heading: the IMU yaw increments (BNO055 in IMUPLUS mode: gyro integrated on the chip, it drifts
slowly but has no jumps), or the rotation of the stance feet (2D Kabsch) when there is no IMU.
Both are integrated, unwrapped (a 360 deg turn ends at 2 pi, not at 0).

Calibration: ``forward`` and ``lateral`` scale the body displacement, ``yaw`` the heading
increments. Measure a few runs (web app, Go tab), the suggested factor is
``factor_in_use * measured / estimated``. docs/odometry.md.

For comparison the commanded velocity (``cmd``) is integrated with the same heading.
Only integrates while ``active`` (walking): standing, sitting and emotes move the body over the
feet, but the robot does not go anywhere.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

LEGS = ("LF", "RF", "LH", "RH")
SCALE_RANGE = (0.2, 5.0)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def yaw_of(R: np.ndarray) -> float:
    """Yaw of a rotation matrix world <- base (ZYX Euler)."""
    return math.atan2(R[1, 0], R[0, 0])


def tilt_of(R: np.ndarray) -> np.ndarray:
    """Roll and pitch only (C_y(pitch) C_x(roll)): base -> heading frame."""
    psi = yaw_of(R)
    c, s = math.cos(psi), math.sin(psi)
    Rz_inv = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz_inv @ R


@dataclass
class Calibration:
    forward: float = 1.0   # x displacement (forward and backward)
    lateral: float = 1.0   # y displacement
    yaw: float = 1.0       # heading increments

    @classmethod
    def from_dict(cls, d: dict | None) -> Calibration:
        c = cls()
        return c.updated(d or {})

    def updated(self, d: dict) -> Calibration:
        """A copy with some factors changed; ValueError for unknown keys or values outside SCALE_RANGE."""
        out = Calibration(**asdict(self))
        names = {f.name for f in fields(self)}
        for k, v in d.items():
            if k not in names:
                raise ValueError(f"unknown calibration factor {k!r} (forward, lateral, yaw)")
            v = float(v)
            if not (SCALE_RANGE[0] <= v <= SCALE_RANGE[1]) or not math.isfinite(v):
                raise ValueError(f"{k} {v} outside [{SCALE_RANGE[0]}, {SCALE_RANGE[1]}]")
            setattr(out, k, v)
        return out

    def to_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def kabsch_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Rotation angle that best maps the 2D points ``a`` onto ``b`` (both centred first)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a * b)))


class LegOdometry:
    def __init__(self, geometries: dict, calibration: Calibration | None = None, contact_band: float = 0.012,
                 max_stance: int = 2, source: str = "legs", yaw_source: str = "imu", max_gap: float = 0.25,
                 velocity_filter: float = 0.15):
        if source not in ("legs", "cmd"):
            raise ValueError(f"odometry source {source!r}: legs | cmd")
        if yaw_source not in ("imu", "legs"):
            raise ValueError(f"odometry yaw source {yaw_source!r}: imu | legs")
        self.geo = {leg: geometries[leg] for leg in LEGS}
        self.cal = calibration or Calibration()
        self.contact_band = float(contact_band)
        self.max_stance = int(max_stance)
        self.source = source
        self.yaw_source = yaw_source
        self.max_gap = float(max_gap)
        self.velocity_filter = float(velocity_filter)
        self.reset()

    @classmethod
    def from_config(cls, raw: dict | None = None, model=None, calibration: Calibration | None = None,
                    **overrides) -> LegOdometry:
        """From ``odometry:`` in config/robot.yaml and the URDF (``mcdog.dynamics.load_model``)."""
        from mcdog.dynamics import leg_geometry, load_model

        model = model or load_model()
        o = dict((raw or {}).get("odometry") or {})
        cal = calibration or Calibration.from_dict(o.get("calibration"))
        kw = {"contact_band": o.get("contact_band", 0.012), "max_stance": o.get("max_stance", 2),
              "source": o.get("source", "legs"), "yaw_source": o.get("yaw_source", "imu"), **overrides}
        return cls({leg: leg_geometry(model, leg) for leg in LEGS}, cal, **kw)

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Pose back to zero (the robot's current place and heading)."""
        self.x = self.y = self.yaw = 0.0
        self.cmd_x = self.cmd_y = 0.0
        self.legs_yaw = 0.0          # heading from the feet alone (comparison / no IMU)
        self.distance = 0.0          # path length, m
        self.v = np.zeros(3)         # vx, vy (body frame), wz: low-pass
        self.stance: list[str] = []
        self.clearance = 0.0         # highest foot above the lowest one in the last sample, m
        self._prev = None
        self._t = None
        self.active = False
        self.have_imu = False

    def feet(self, q: dict) -> np.ndarray:
        """Feet in the base frame, (4, 3) in LEGS order."""
        from mcdog.dynamics import leg_fk

        return np.array([leg_fk(self.geo[leg], [q[f"{leg}_HAA"], q[f"{leg}_HFE"], q[f"{leg}_KFE"]])
                         for leg in LEGS])

    def update(self, t: float, q: dict, R_world_base: np.ndarray | None = None, active: bool = True,
               cmd=None) -> None:
        """One sample: joint angles (rad, by name), orientation from the IMU (None when there is
        none or it is stale), whether the robot walks, the commanded (vx, vy, wz)."""
        p_B = self.feet(q)
        if R_world_base is not None:
            R = np.asarray(R_world_base, float)
            yaw_raw = yaw_of(R)
            p_H = p_B @ tilt_of(R).T
        else:
            yaw_raw = None
            p_H = p_B
        z = p_H[:, 2] - p_H[:, 2].min()
        self.clearance = float(z.max())
        cur = (t, p_H, z, yaw_raw)
        prev, self._prev = self._prev, cur
        self.active = bool(active)
        self.have_imu = yaw_raw is not None
        if prev is None or not active:
            self.v[:] = 0.0
            self.stance = []
            return
        dt = t - prev[0]
        if dt <= 0 or dt > self.max_gap:
            return
        p0, z0, yaw0 = prev[1], prev[2], prev[3]

        # stance feet: low in both samples, at most max_stance of them, at least the lowest one
        score = np.maximum(z0, z)
        order = np.argsort(score)
        idx = [i for i in order if score[i] <= self.contact_band][: self.max_stance] or [int(order[0])]
        self.stance = [LEGS[i] for i in idx]

        d_legs = -kabsch_angle(p0[idx, :2], p_H[idx, :2]) if len(idx) >= 2 else 0.0
        if self.yaw_source == "imu" and yaw_raw is not None and yaw0 is not None:
            dpsi = self.cal.yaw * wrap(yaw_raw - yaw0)
        else:
            dpsi = self.cal.yaw * d_legs
        self.legs_yaw += d_legs

        if self.source == "legs":
            d = np.mean(p0[idx, :2] - p_H[idx, :2] @ rot2(dpsi).T, axis=0)
            d = d * np.array([self.cal.forward, self.cal.lateral])
        else:
            c = np.zeros(3) if cmd is None else np.asarray(cmd, float)
            d = np.array([c[0] * self.cal.forward, c[1] * self.cal.lateral]) * dt
        step = rot2(self.yaw) @ d
        self.x += float(step[0])
        self.y += float(step[1])
        self.distance += float(np.hypot(*d))
        if cmd is not None:
            c = np.asarray(cmd, float)
            cs = rot2(self.yaw) @ c[:2] * dt
            self.cmd_x += float(cs[0])
            self.cmd_y += float(cs[1])
        self.yaw += dpsi
        a = min(1.0, dt / max(self.velocity_filter, 1e-6))
        self.v += a * (np.array([d[0] / dt, d[1] / dt, dpsi / dt]) - self.v)
        self._t = t

    def state(self) -> dict:
        """JSON-serialisable state (odometry_node/state, web app)."""
        r = lambda v, n=4: round(float(v), n)  # noqa: E731
        return {"x": r(self.x), "y": r(self.y), "yaw": r(self.yaw, 5), "distance": r(self.distance, 3),
                "vx": r(self.v[0], 3), "vy": r(self.v[1], 3), "wz": r(self.v[2], 3),
                "cmd": {"x": r(self.cmd_x), "y": r(self.cmd_y)}, "legs_yaw": r(self.legs_yaw, 5),
                "active": self.active, "imu": self.have_imu, "stance": list(self.stance),
                "clearance": r(self.clearance), "source": self.source, "yaw_source": self.yaw_source,
                "contact_band": self.contact_band, "calibration": self.cal.to_dict()}


# ----------------------------------------------------------------------------- calibration file
def calibration_file() -> Path:
    """Where the factors set in the web app are kept: $MCDOG_ODOMETRY or ~/.local/share/mcdog/odometry.yaml."""
    return Path(os.environ.get("MCDOG_ODOMETRY") or Path.home() / ".local/share/mcdog/odometry.yaml").expanduser()


def load_calibration(raw: dict | None = None, path: str | Path | None = None) -> Calibration:
    """``odometry.calibration`` of config/robot.yaml, overridden by the calibration file (if any)."""
    cal = Calibration.from_dict(((raw or {}).get("odometry") or {}).get("calibration"))
    p = Path(path).expanduser() if path else calibration_file()
    if p.is_file():
        import yaml

        data = yaml.safe_load(p.read_text()) or {}
        cal = cal.updated({k: v for k, v in (data.get("calibration") or data).items() if k in asdict(cal)})
    return cal


def save_calibration(cal: Calibration, path: str | Path | None = None) -> Path:
    import yaml

    p = Path(path).expanduser() if path else calibration_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("# odometry calibration, written by odometry_node (web app Go tab), docs/odometry.md\n"
                   + yaml.safe_dump({"calibration": cal.to_dict(), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                    sort_keys=False))
    tmp.replace(p)
    return p
