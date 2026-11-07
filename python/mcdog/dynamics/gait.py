"""Statically stable crawl gait, solved purely kinematically (S4: IK, S7: support / contacts).

One cycle, the feet in the world frame, the base never rotates:

    for leg in sequence (default LH, LF, RH, RF):
        shift   move the base (feet fixed) until the CoM lies inside the triangle of the three
                other feet with at least ``margin`` to every edge
        swing   that foot moves forward by ``step_length`` on a half circle (height = L / 2 unless
                ``step_height`` is set), the other three stay where they are
    body        move the base forward by ``step_length`` (all four feet down)

Every sample is ``whole_body_ik`` (closed-form leg IK in the base frame, S4 p10). The result is
a joint trajectory for position control: the servos in position mode, the PD on the Pi in PWM
mode, or MuJoCo's position actuators. Optionally each joint goal is shifted by the static torque
of the current support (``static_torques``) divided by the joint stiffness: the gravity
compensation of S6 p12 for a position-controlled joint (``q_goal = q* + g_hat / kp``).

Statics only: the phases are slow (seconds) on purpose. See docs/kinematics-dynamics.md#7-crawl-gait.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mcdog.dynamics.kinematics import com_position, foot_positions, whole_body_ik
from mcdog.dynamics.model import RobotModel


@dataclass
class CrawlParams:
    step_length: float = 0.03        # m per cycle (every foot, then the body)
    step_height: float | None = None  # m, None = step_length / 2 (a half circle)
    margin: float = 0.02             # m, CoM distance to every edge of the support triangle
    t_shift: float = 1.5             # s per body shift before a swing
    t_swing: float = 1.0             # s per swing
    t_body: float = 1.5              # s for the body forward phase
    rate: float = 50.0               # Hz, samples of the output trajectory
    sequence: tuple[str, ...] = ("LH", "LF", "RH", "RF")
    base_height: float | None = None  # m, None = from the stand pose with the feet on the ground
    knee: int = -1                   # IK branch: knee behind the foot
    foot_radius: float = 0.01        # m, foot sphere: its centre is this high when the foot is down


@dataclass
class GaitTrajectory:
    t: np.ndarray                    # (N,)
    q_j: np.ndarray                  # (N, 12) joint targets, canonical order
    I_r_IB: np.ndarray               # (N, 3) planned base position
    feet: np.ndarray                 # (N, 4, 3) planned foot centres (legs in model order)
    contact: np.ndarray              # (N, 4) bool, planned stance legs
    com: np.ndarray                  # (N, 3) CoM of the planned configuration
    phase: list[str] = field(default_factory=list)
    legs: list[str] = field(default_factory=list)

    def margin(self) -> np.ndarray:
        """Static stability margin of the planned CoM w.r.t. the planned support polygon (m)."""
        return np.array([support_margin(self.feet[i, self.contact[i], :2], self.com[i, :2])
                         for i in range(len(self.t))])


def support_margin(points_xy, c_xy) -> float:
    """Signed distance of ``c`` to the nearest edge of the convex support polygon (> 0 inside)."""
    P = np.asarray(points_xy, float)
    if len(P) < 3:
        return -np.inf
    centre = P.mean(axis=0)
    P = P[np.argsort(np.arctan2(P[:, 1] - centre[1], P[:, 0] - centre[0]))]
    d = np.inf
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)        # inward normal (counter-clockwise order)
        d = min(d, float(n @ (np.asarray(c_xy) - a)))
    return d


def _incenter(P) -> np.ndarray:
    a = np.linalg.norm(P[1] - P[2])
    b = np.linalg.norm(P[0] - P[2])
    c = np.linalg.norm(P[0] - P[1])
    return (a * P[0] + b * P[1] + c * P[2]) / (a + b + c)


def com_target(support_xy, c_xy, margin: float) -> np.ndarray:
    """Closest point on the line from ``c`` to the triangle's incentre with ``margin`` to every edge.

    The margin along that line is concave (minimum of linear functions), so the first point that
    reaches it is found by bisection. If even the incentre has less margin, the incentre is returned.
    """
    c = np.asarray(c_xy, float)
    inc = _incenter(np.asarray(support_xy, float))
    if support_margin(support_xy, c) >= margin:
        return c
    if support_margin(support_xy, inc) <= margin:
        return inc
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if support_margin(support_xy, c + mid * (inc - c)) >= margin:
            hi = mid
        else:
            lo = mid
    return c + hi * (inc - c)


def _smooth(s):
    return 0.5 * (1.0 - np.cos(np.pi * np.clip(s, 0.0, 1.0)))


class _Planner:
    def __init__(self, model: RobotModel, p: CrawlParams):
        self.model, self.p = model, p
        self.legs = list(model.legs)
        q = model.q_from_joints(model.pose("stand"))
        feet = foot_positions(model, q)
        z0 = -feet[:, 2].min() + p.foot_radius
        q[2] = z0 if p.base_height is None else p.base_height
        feet = foot_positions(model, model.q_from_joints(model.pose("stand"), (0, 0, z0)))
        feet[:, 2] = p.foot_radius
        self.base = q[:3].copy()
        self.feet = feet
        self.C = np.eye(3)
        self.rows = []

    def ik(self, base, feet):
        q_j = whole_body_ik(self.model, base, self.C, dict(zip(self.legs, feet)), self.p.knee)
        lim = self.model.joint_limits()
        if np.any(q_j < lim[:, 0]) or np.any(q_j > lim[:, 1]):
            raise ValueError("crawl gait leaves the joint limits, use a shorter step or a lower margin")
        return q_j

    def com(self, base, feet):
        return com_position(self.model, self.model.q_from_joints(self.ik(base, feet), base))

    def emit(self, base, feet, contact, phase):
        q_j = self.ik(base, feet)
        com = com_position(self.model, self.model.q_from_joints(q_j, base))
        self.rows.append((q_j, base.copy(), feet.copy(), contact.copy(), com, phase))

    def move_base(self, target, duration, contact, phase):
        start = self.base.copy()
        n = max(1, int(round(duration * self.p.rate)))
        for i in range(1, n + 1):
            self.emit(start + _smooth(i / n) * (target - start), self.feet, contact, phase)
        self.base = target.copy()

    def shift_for(self, leg: str):
        k = self.legs.index(leg)
        support = np.delete(self.feet[:, :2], k, axis=0)
        base = self.base.copy()
        for _ in range(4):                       # the CoM moves with the base, legs change a little
            c = self.com(base, self.feet)[:2]
            target = com_target(support, c, self.p.margin)
            if np.linalg.norm(target - c) < 1e-5:
                break
            base[:2] += target - c
        self.move_base(base, self.p.t_shift, np.ones(4, bool), f"shift {leg}")

    def swing(self, leg: str):
        k = self.legs.index(leg)
        L = self.p.step_length
        h = L / 2 if self.p.step_height is None else self.p.step_height
        start = self.feet[k].copy()
        contact = np.ones(4, bool)
        contact[k] = False
        n = max(1, int(round(self.p.t_swing * self.p.rate)))
        for i in range(1, n + 1):
            phi = np.pi * _smooth(i / n)         # angle on the half circle, zero speed at both ends
            feet = self.feet.copy()
            feet[k] = start + [0.5 * L * (1 - np.cos(phi)), 0.0, h * np.sin(phi)]
            self.emit(self.base, feet, contact if i < n else np.ones(4, bool), f"swing {leg}")
        self.feet[k] = start + [L, 0.0, 0.0]

    def body(self):
        self.move_base(self.base + [self.p.step_length, 0.0, 0.0], self.p.t_body, np.ones(4, bool), "body")


def plan_crawl(model: RobotModel, cycles: int = 2, params: CrawlParams | None = None,
               t_hold: float = 1.0) -> GaitTrajectory:
    """Joint trajectory of ``cycles`` crawl cycles, starting and ending in the stand pose."""
    p = params or CrawlParams()
    pl = _Planner(model, p)
    for _ in range(int(round(t_hold * p.rate))):
        pl.emit(pl.base, pl.feet, np.ones(4, bool), "hold")
    for _ in range(cycles):
        for leg in p.sequence:
            pl.shift_for(leg)
            pl.swing(leg)
        pl.body()
    # back to the middle of the four feet (the base ends shifted after the last balance move)
    centre = pl.feet[:, :2].mean(axis=0) - (pl.com(pl.base, pl.feet)[:2] - pl.base[:2])
    pl.move_base(np.array([centre[0], centre[1], pl.base[2]]), p.t_shift, np.ones(4, bool), "centre")
    q_j, base, feet, contact, com, phase = zip(*pl.rows)
    t = np.arange(len(q_j)) / p.rate
    return GaitTrajectory(t, np.array(q_j), np.array(base), np.array(feet), np.array(contact),
                          np.array(com), list(phase), pl.legs)


def goal_offsets(model: RobotModel, traj: GaitTrajectory, kp: float) -> np.ndarray:
    """``g_hat / kp`` per sample: shifts position goals so that a joint PD with stiffness ``kp``
    holds the planned angle against the static load of the current support (S6 p12)."""
    from mcdog.dynamics.control import static_torques
    out = np.zeros_like(traj.q_j)
    for i in range(len(traj.t)):
        feet = [leg for leg, c in zip(traj.legs, traj.contact[i]) if c]
        tau, _ = static_torques(model, model.q_from_joints(traj.q_j[i], traj.I_r_IB[i]), feet)
        out[i] = tau / kp
    return out


def sample(traj: GaitTrajectory, t: float, q_offset: np.ndarray | None = None) -> np.ndarray:
    """Joint targets at time ``t`` (linear interpolation, held after the end)."""
    i = np.searchsorted(traj.t, t)
    if i <= 0:
        q = traj.q_j[0] + (0 if q_offset is None else q_offset[0])
        return q
    if i >= len(traj.t):
        return traj.q_j[-1] + (0 if q_offset is None else q_offset[-1])
    w = (t - traj.t[i - 1]) / (traj.t[i] - traj.t[i - 1])
    q = (1 - w) * traj.q_j[i - 1] + w * traj.q_j[i]
    if q_offset is not None:
        q = q + (1 - w) * q_offset[i - 1] + w * q_offset[i]
    return q
