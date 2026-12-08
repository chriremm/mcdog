"""SLAM in the web app: the live poses of mcdog_slam (slam/orbslam3, docs/slam.md) in metres on the odometry's floor.

mcdog_slam sends every frame as a JSON line over UDP to 127.0.0.1:9870 and the map points every 2 s.
ORB-SLAM3 with one camera has no scale and its own axes (the first keyframe's camera: x right, y down,
z forward). The leg odometry knows metres and the floor. So pairs (SLAM position, odometry position)
are collected while both run, and a 2D similarity (scale, rotation, shift, possibly mirrored: the camera
may be mounted upside down) maps the SLAM floor plane onto the odometry's (Umeyama). After a loop
closure the SLAM map moves, so the fit always uses the newest pairs.

Status (the web app's "slam"): state, tracked points, keyframes, map points, fps, age, and once aligned
x, y (m), yaw (rad) in the odometry's frame plus scale and the fit's error.
"""
from __future__ import annotations

import asyncio
import json
import math
import time

import numpy as np

STATES = {-1: "not ready", 0: "no images", 1: "initialising", 2: "tracking", 3: "recently lost", 4: "lost",
          5: "tracking"}


def fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """dst ≈ s * R @ src + t for N x 2 points, R a rotation or a reflection, whichever fits better (a
    camera mounted upside down mirrors the SLAM floor plane). Returns (s, R, t, rms error in dst units)."""
    ms, md = src.mean(0), dst.mean(0)
    a0, b = src - ms, dst - md
    norm = (a0 ** 2).sum()
    if norm < 1e-12:
        raise ValueError("no motion")
    best = None
    for sign in (1.0, -1.0):
        m = np.diag([1.0, sign])
        a = a0 @ m                       # mirror first (sign -1), then the best rotation in closed form
        ang = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
        c, si = math.cos(ang), math.sin(ang)
        r = np.array([[c, -si], [si, c]]) @ m
        s = float((b * (a0 @ r.T)).sum() / norm)
        if s <= 0:
            continue
        rms = float(np.sqrt(((s * a0 @ r.T - b) ** 2).sum(1).mean()))
        if best is None or rms < best[3]:
            best = (s, r, md - s * r @ ms, rms)
    if best is None:
        raise ValueError("no fit")
    return best


def floor_xy(p) -> tuple[float, float]:
    """SLAM camera-frame position -> its two floor coordinates (z forward, x sideways of the first
    keyframe; the camera looks roughly level, y is up/down)."""
    return float(p[2]), float(p[0])


class SlamFeed(asyncio.DatagramProtocol):
    MIN_STEP = 0.03          # m of odometry between two pairs
    MIN_PATH = 0.6           # m walked before the fit is trusted
    MAX_PAIRS = 400

    def __init__(self, odometry=None):
        self.odometry = odometry      # callable -> {"x", "y", "yaw", "age"} or None
        self.last: dict | None = None
        self.t_last = 0.0
        self.n = 0
        self.t_rate, self.fps = time.monotonic(), 0.0
        self.points: list = []
        self.points_new: list = []
        self.points_t = 0.0
        self.map_id = None
        self.pairs: list[tuple[float, float, float, float]] = []
        self.path = 0.0
        self.fit: tuple | None = None
        self.listeners: set[asyncio.Queue] = set()   # /api/slam/stream: every line as it came (recordings)

    # ------------------------------------------------------------------ UDP
    def datagram_received(self, data: bytes, addr) -> None:
        try:
            m = json.loads(data)
        except ValueError:
            return
        for q in list(self.listeners):
            try:
                q.put_nowait(data)
            except asyncio.QueueFull:          # a slow recorder misses lines instead of holding things up
                pass
        if "points_begin" in m:
            self.points_new = []
        elif "points" in m:
            self.points_new.extend(m["points"])
            if m.get("last"):
                self.points, self.points_new, self.points_t = self.points_new, [], time.monotonic()
        else:
            self.frame(m)

    def frame(self, m: dict) -> None:
        now = time.monotonic()
        self.last, self.t_last = m, now
        self.n += 1
        if now - self.t_rate >= 2.0:
            self.fps, self.n, self.t_rate = self.n / (now - self.t_rate), 0, now
        if m.get("map") != self.map_id:      # a new map (lost and started again): the old pairs do not fit it
            self.map_id = m.get("map")
            self.reset_fit()
        if m.get("big"):                     # loop closure / merge: the map moved, keep only new pairs
            self.pairs = self.pairs[-10:]
        pose = m.get("pose")
        odo = self.odometry() if self.odometry else None
        if not pose or not odo or (odo.get("age") or 0) > 0.5:
            return
        sx, sy = floor_xy(pose)
        ox, oy = float(odo["x"]), float(odo["y"])
        if self.pairs:
            step = math.hypot(ox - self.pairs[-1][2], oy - self.pairs[-1][3])
            if step < self.MIN_STEP:
                return
            self.path += step
        self.pairs.append((sx, sy, ox, oy))
        del self.pairs[:-self.MAX_PAIRS]
        if self.path >= self.MIN_PATH and len(self.pairs) >= 10:
            p = np.array(self.pairs)
            try:
                self.fit = fit_similarity_2d(p[:, :2], p[:, 2:])
            except (ValueError, np.linalg.LinAlgError):
                pass

    def reset_fit(self) -> None:
        self.pairs, self.path, self.fit = [], 0.0, None

    # ------------------------------------------------------------------ out
    def to_floor(self, sx: float, sy: float) -> tuple[float, float] | None:
        if self.fit is None:
            return None
        s, r, t, _ = self.fit
        x, y = s * r @ np.array([sx, sy]) + t
        return float(x), float(y)

    def status(self) -> dict | None:
        if self.last is None:
            return None
        m, age = self.last, time.monotonic() - self.t_last
        out = {"state": STATES.get(m.get("state"), str(m.get("state"))), "tracked": m.get("tracked"),
               "keyframes": m.get("kf"), "points": m.get("mp"), "fps": round(self.fps, 1), "age": round(age, 2),
               "ms": m.get("ms"), "aligned": self.fit is not None, "pairs": len(self.pairs),
               "path": round(self.path, 2)}
        pose = m.get("pose")
        if self.fit is not None:
            s, r, _, rms = self.fit
            out.update(scale=round(float(s), 4), fit_rms=round(rms, 3), mirrored=bool(np.linalg.det(r) < 0))
            if pose and age < 1.0:
                xy = self.to_floor(*floor_xy(pose))
                fwd = _forward(pose[3:7])      # the camera's viewing direction on the floor
                d = r @ np.array(floor_xy(fwd))
                out.update(x=round(xy[0], 3), y=round(xy[1], 3), yaw=round(math.atan2(d[1], d[0]), 3))
        return out

    def points_floor(self, limit: int = 4000) -> dict:
        """The map points on the floor plan (m, odometry frame) with their height (SLAM units times the
        scale, sign as the SLAM y axis: for a camera mounted upside down up is +)."""
        pts = self.points[:: max(1, len(self.points) // limit)]
        if self.fit is None:
            return {"aligned": False, "points": [], "count": len(self.points)}
        s, r, t, _ = self.fit
        a = np.array([floor_xy(p) for p in pts]) if pts else np.zeros((0, 2))
        xy = (s * a @ r.T + t) if len(a) else a
        h = [round(float(p[1]) * s, 3) for p in pts]
        return {"aligned": True, "count": len(self.points), "age": round(time.monotonic() - self.points_t, 1),
                "points": [[round(float(x), 3), round(float(y), 3), hh] for (x, y), hh in zip(xy, h)]}


def _forward(q) -> tuple[float, float, float]:
    """Rotate the camera's optical axis (0, 0, 1) by the quaternion [qx, qy, qz, qw]."""
    x, y, z, w = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


async def start(odometry=None, port: int = 9870) -> tuple[asyncio.DatagramTransport, SlamFeed]:
    loop = asyncio.get_running_loop()
    return await loop.create_datagram_endpoint(lambda: SlamFeed(odometry), local_addr=("127.0.0.1", port))
