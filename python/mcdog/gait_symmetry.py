"""Gait symmetry: why does the robot drift when it should walk straight? (docs/gait-symmetry.md)

Works on the robot's recordings (tools/gait_symmetry_record.py) and on the simulation
(sim/isaaclab/scripts/gait_symmetry_sim.py) with the same code, so both are judged alike:

* ``segments``: stretches of constant velocity command (the first ``settle`` s cut off)
* ``gait_metrics``: per leg contact (kinematic: the foot's height in the gravity frame, or the
  simulator's contact force), stride period, duty factor, phase against LF, stance stroke
  (step length relative to the body), swing height, touchdown / lift-off position, mean joint
  angles, tracking error, load; for the body: tilt, yaw rate, yaw drift per metre
* ``stand_check``: standing still, all four feet on a level floor: what the joint encoders and the
  IMU say about the floor. Kinematic tilt vs IMU tilt (= IMU mounting or calibration error), the
  diagonal "twist" of the feet (only leg calibration / leg length can cause it), the load per
  leg, the gyro bias.

Joint angles are what the encoders read (in the sim: true angle + the simulated calibration
error), angles in rad internally, reported in deg; heights in mm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LEGS = ("LF", "RF", "LH", "RH")
KINDS = ("HAA", "HFE", "KFE")
JOINTS = tuple(f"{leg}_{k}" for leg in LEGS for k in KINDS)
# mirror sign to compare a right joint with its left twin: HAA turns about +x on both sides,
# so the mirror image of a left HAA angle is minus that angle; HFE / KFE turn about +y
MIRROR = {"HAA": -1.0, "HFE": 1.0, "KFE": 1.0}
PAIRS = (("LF", "RF"), ("LH", "RH"))


# ----------------------------------------------------------------------------- data
@dataclass
class GaitData:
    """One robot, samples on a uniform time grid. Joint arrays (N, 12) in JOINTS order."""

    t: np.ndarray                  # s
    q: np.ndarray                  # rad, as the encoders read it
    q_target: np.ndarray           # rad, joint target sent to the servos
    R: np.ndarray                  # (N, 3, 3) world <- base (IMU on the robot, ground truth in sim)
    cmd: np.ndarray                # (N, 3) vx, vy, wz commanded
    walking: np.ndarray            # (N,) bool: policy mode "walk"
    load: np.ndarray | None = None       # N*m per joint (estimate from the PWM duty on the robot)
    gyro: np.ndarray | None = None       # (N, 3) rad/s, base frame
    contact: np.ndarray | None = None    # (N, 4) bool, ground truth (sim only)
    pos: np.ndarray | None = None        # (N, 2) m: ground truth (sim) or leg odometry (robot)
    pos_is_truth: bool = False
    label: str = ""
    source: str = ""                     # "robot" | "sim"
    meta: dict = field(default_factory=dict)

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t)))


def quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def yaw_roll_pitch(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZYX Euler angles (rad) of world <- base; yaw unwrapped."""
    yaw = np.unwrap(np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    pitch = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    return yaw, roll, pitch


def _reorder(names, arr: np.ndarray) -> np.ndarray:
    names = [str(n) for n in names]
    return arr[..., [names.index(j) for j in JOINTS]]


def _interp(t_new, t, v):
    v = np.asarray(v, float)
    if v.ndim == 1:
        return np.interp(t_new, t, v)
    flat = v.reshape(len(t), -1)
    out = np.stack([np.interp(t_new, t, flat[:, i]) for i in range(flat.shape[1])], 1)
    return out.reshape((len(t_new),) + v.shape[1:])


def _hold(t_new, t, v):
    """Zero-order hold (last value at or before t_new; the first value before the first sample)."""
    idx = np.clip(np.searchsorted(t, t_new, side="right") - 1, 0, len(t) - 1)
    return np.asarray(v)[idx]


def from_robot(rec: dict, rate: float = 100.0, stall_torque: float = 2.94, max_velocity: float = 4.4,
               label: str = "") -> GaitData:
    """tools/gait_symmetry_record.py npz -> GaitData. Times: monotonic receive times (s)."""
    names = [str(n) for n in rec["joint_names"]]
    act = np.asarray(rec["act"], float)
    t_act = np.asarray(rec["act_rx"], float)
    j = act[:, 2:].reshape(len(act), len(names), 5)
    t0, t1 = t_act[0], t_act[-1]
    t = np.arange(t0, t1, 1.0 / rate)
    q_t = _reorder(names, _interp(t, t_act, j[:, :, 0]))
    q = _reorder(names, _interp(t, t_act, j[:, :, 1]))
    qd = _reorder(names, _interp(t, t_act, j[:, :, 2]))
    duty = _reorder(names, _interp(t, t_act, j[:, :, 3]))
    # motor torque = stall * duty - stall / v_max * qd (back-EMF); at the joint (gear included)
    load = stall_torque * duty - stall_torque / max_velocity * qd
    imu = np.asarray(rec["imu"], float)
    t_imu = np.asarray(rec["imu_rx"], float)
    qi = _interp(t, t_imu, imu[:, 1:5])
    R = quat_wxyz_to_R(qi)
    gyro = _interp(t, t_imu, imu[:, 5:8])
    if len(rec.get("cmd_rx", [])):
        cmd = _hold(t, np.asarray(rec["cmd_rx"], float), np.asarray(rec["cmd"], float))
        cmd[t < rec["cmd_rx"][0]] = 0.0
    else:
        cmd = np.zeros((len(t), 3))
    if len(rec.get("mode_rx", [])):
        mode = _hold(t, np.asarray(rec["mode_rx"], float), np.asarray(rec["mode"]).astype(str))
        walking = mode == "walk"
    else:
        walking = np.linalg.norm(cmd, axis=1) > 1e-3
    pos = None
    if len(rec.get("odo_rx", [])) > 2:
        pos = _interp(t, np.asarray(rec["odo_rx"], float), np.asarray(rec["odo_xy"], float))
    meta = {k: (rec[k].item() if hasattr(rec[k], "item") and np.ndim(rec[k]) == 0 else rec[k])
            for k in ("label", "policy", "git", "meta_json") if k in rec}
    return GaitData(t - t0, q, q_t, R, cmd, walking, load=load, gyro=gyro, pos=pos, pos_is_truth=False,
                    label=label or str(meta.get("label", "")), source="robot", meta=meta)


def sim_bias(label: str) -> dict[str, float]:
    """Calibration error (rad) of a sim robot from its label ``cal:<joint>:<deg>``."""
    kind, *v = label.split(":")
    return {v[0]: math.radians(float(v[1]))} if kind == "cal" else {}


def from_sim(rec: dict, robot: int = 0) -> GaitData:
    """sim/isaaclab/scripts/gait_symmetry_sim.py npz -> GaitData of one robot."""
    names = [str(n) for n in rec["joint_names"]]
    label = str(rec["labels"][robot])
    dt = float(rec["dt"])
    n = rec["q"].shape[1]
    alive = np.asarray(rec["alive"][robot], bool)
    n = int(alive.sum()) if not alive.all() else n   # stop at a fall / reset
    t = np.arange(n) * dt
    q = _reorder(names, np.asarray(rec["q"][robot, :n], float))
    for name, b in sim_bias(label).items():   # what the (miscalibrated) encoder reads
        q[:, JOINTS.index(name)] += b
    q_t = _reorder(names, np.asarray(rec["q_target"][robot, :n], float))
    load = _reorder(names, np.asarray(rec["tau"][robot, :n], float)) if "tau" in rec else None
    R = quat_wxyz_to_R(np.asarray(rec["quat"][robot, :n], float))
    cmd = np.asarray(rec["cmd"][robot, :n], float)
    contact = np.asarray(rec["f_foot"][robot, :n], float) > 1.0
    yaw, _, _ = yaw_roll_pitch(R)
    gyro = np.zeros((n, 3))
    gyro[1:, 2] = np.diff(yaw) / dt
    return GaitData(t, q, q_t, R, cmd, np.linalg.norm(cmd, axis=1) > 1e-3, load=load, gyro=gyro, contact=contact,
                    pos=np.asarray(rec["pos"][robot, :n, :2], float), pos_is_truth=True, label=label, source="sim",
                    meta={"policy": str(rec.get("policy", "")), "task": str(rec.get("task", ""))})


# ----------------------------------------------------------------------------- kinematics
_GEO = None


def leg_geometry() -> dict:
    global _GEO
    if _GEO is None:
        from mcdog.dynamics import leg_geometry as lg
        from mcdog.dynamics import load_model

        model = load_model()
        _GEO = {leg: lg(model, leg) for leg in LEGS}
    return _GEO


def feet_base(q: np.ndarray) -> np.ndarray:
    """(N, 4, 3) foot centres in the base frame from the joint angles (N, 12)."""
    from mcdog.dynamics import leg_fk

    geo = leg_geometry()
    out = np.empty((len(q), 4, 3))
    for i, leg in enumerate(LEGS):
        qq = q[:, 3 * i:3 * i + 3]
        for k in range(len(q)):
            out[k, i] = leg_fk(geo[leg], qq[k])
    return out


def heading_frame(R: np.ndarray, p_B: np.ndarray) -> np.ndarray:
    """Feet (N, 4, 3) from the base frame into the heading frame (gravity aligned, yaw removed)."""
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz_inv = np.zeros_like(R)
    Rz_inv[:, 0, 0], Rz_inv[:, 0, 1], Rz_inv[:, 1, 0], Rz_inv[:, 1, 1], Rz_inv[:, 2, 2] = c, s, -s, c, 1.0
    tilt = Rz_inv @ R
    return np.einsum("nij,nkj->nki", tilt, p_B)


def kinematic_contact(z: np.ndarray, enter: float = 0.25, leave: float = 0.45) -> np.ndarray:
    """Stance per leg from the foot height (N, 4) in the gravity frame: each leg against its own
    low / high level (5th / 95th percentile), with hysteresis. Own levels per leg, so a constant
    leg-length or calibration error does not shift the contact timing."""
    out = np.zeros(z.shape, bool)
    for i in range(z.shape[1]):
        lo, hi = np.percentile(z[:, i], [5, 95])
        span = max(hi - lo, 1e-4)
        down = True
        for k, v in enumerate(z[:, i]):
            r = (v - lo) / span
            down = r < leave if down else r < enter
            out[k, i] = down
    return out


def _runs(c: np.ndarray):
    """(start, end, value) of the runs of a bool sequence."""
    idx = np.flatnonzero(np.diff(c.astype(int))) + 1
    starts = np.r_[0, idx]
    ends = np.r_[idx, len(c)]
    return [(int(a), int(b), bool(c[a])) for a, b in zip(starts, ends)]


def debounce(contact: np.ndarray, min_samples: int) -> np.ndarray:
    """Drop short blips: first fill air gaps shorter than ``min_samples`` inside a stance (a foot
    that skips), then remove stances shorter than that (a swing foot brushing the floor)."""
    out = np.array(contact, bool, copy=True)
    if min_samples <= 1:
        return out
    for i in range(out.shape[1]):
        c = out[:, i]
        for a, b, v in _runs(c):
            if not v and b - a < min_samples and a > 0 and b < len(c):
                c[a:b] = True
        for a, b, v in _runs(c):
            if v and b - a < min_samples:
                c[a:b] = False
    return out


# ----------------------------------------------------------------------------- segments
@dataclass
class Segment:
    i0: int
    i1: int          # exclusive
    cmd: np.ndarray  # median command

    def name(self) -> str:
        vx, vy, wz = self.cmd
        s = f"vx {vx:+.2f}"
        if abs(vy) > 0.005:
            s += f" vy {vy:+.2f}"
        if abs(wz) > 0.005:
            s += f" wz {wz:+.2f}"
        return s


def segments(d: GaitData, settle: float = 1.5, min_len: float = 3.0, tol=(0.02, 0.02, 0.05),
             min_speed: float = 0.05) -> list[Segment]:
    """Stretches of walking with a (nearly) constant command and |vx| or |vy| >= min_speed."""
    tol = np.asarray(tol)
    out, i, n = [], 0, len(d.t)
    while i < n:
        if not d.walking[i] or np.hypot(d.cmd[i, 0], d.cmd[i, 1]) < min_speed:
            i += 1
            continue
        j = i
        ref = d.cmd[i]
        while j < n and d.walking[j] and np.all(np.abs(d.cmd[j] - ref) <= tol):
            j += 1
        k0 = int(np.searchsorted(d.t, d.t[i] + settle))
        if k0 < j and d.t[j - 1] - d.t[k0] >= min_len:
            out.append(Segment(k0, j, np.median(d.cmd[k0:j], axis=0)))
        i = max(j, i + 1)
    return out


# ----------------------------------------------------------------------------- metrics
def _edges(c: np.ndarray):
    """Touchdown and lift-off indices of one leg's contact sequence."""
    dc = np.diff(c.astype(int))
    return np.flatnonzero(dc == 1) + 1, np.flatnonzero(dc == -1) + 1


def _circ_mean(phases: np.ndarray) -> float:
    if len(phases) == 0:
        return float("nan")
    a = np.angle(np.mean(np.exp(2j * np.pi * phases)))
    return float((a / (2 * np.pi)) % 1.0)


def gait_metrics(d: GaitData, seg: Segment, contact_source: str = "auto", min_phase: float = 0.08) -> dict:
    """Everything for one segment. ``contact_source``: auto (sim: force, robot: kinematic) |
    kinematic | force. Stance and air phases shorter than ``min_phase`` s count as blips."""
    s = slice(seg.i0, seg.i1)
    t = d.t[s]
    q, qt, R = d.q[s], d.q_target[s], d.R[s]
    p_H = heading_frame(R, feet_base(q))
    z = p_H[:, :, 2]
    if contact_source == "force" or (contact_source == "auto" and d.contact is not None):
        contact = d.contact[s]
        csrc = "force"
    else:
        contact = kinematic_contact(z)
        csrc = "kinematic"
    contact = debounce(contact, max(2, int(round(min_phase / d.dt))))
    dur = float(t[-1] - t[0])
    yaw, roll, pitch = yaw_roll_pitch(R)
    if d.pos is not None:
        p = d.pos[s]
        h0 = yaw[0]
        dxy = p[-1] - p[0]
        forward = float(math.cos(h0) * dxy[0] + math.sin(h0) * dxy[1])
        lateral = float(-math.sin(h0) * dxy[0] + math.cos(h0) * dxy[1])
        dist = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    else:
        forward = lateral = float("nan")
        dist = abs(float(seg.cmd[0])) * dur
    dist_cmd = float(np.hypot(seg.cmd[0], seg.cmd[1]) * dur)
    dyaw = math.degrees(float(yaw[-1] - yaw[0]))
    body = {
        "duration_s": dur, "distance_m": dist, "distance_cmd_m": dist_cmd,
        "forward_m": forward, "lateral_m": lateral,
        "lateral_per_m": lateral / dist if dist > 0.05 else float("nan"),
        "yaw_deg": dyaw, "yaw_rate_dps": dyaw / dur,
        "yaw_per_m": dyaw / dist if dist > 0.05 else float("nan"),
        "yaw_per_m_cmd": dyaw / dist_cmd if dist_cmd > 0.05 else float("nan"),
        "roll_deg": math.degrees(float(np.mean(roll))), "pitch_deg": math.degrees(float(np.mean(pitch))),
        "speed_mps": dist / dur, "pos_is_truth": d.pos_is_truth, "contact": csrc,
    }
    legs = {}
    td_lf = None
    period_all = []
    for i, leg in enumerate(LEGS):
        c = contact[:, i]
        td, lo = _edges(c)
        if leg == "LF":
            td_lf = td
        periods = np.diff(t[td]) if len(td) > 1 else np.array([])
        T = float(np.median(periods)) if len(periods) else float("nan")
        period_all.append(T)
        # full cycles only: from the first to the last touchdown
        duty = float(c[td[0]:td[-1]].mean()) if len(td) > 1 else float("nan")
        strokes, td_x, lo_x, swing_h, stance_z = [], [], [], [], []
        for a in td:
            later = lo[lo > a]
            if len(later) == 0:
                continue
            b = later[0]
            strokes.append(p_H[a, i, 0] - p_H[b - 1, i, 0])   # the foot moves backwards under the body
            td_x.append(p_H[a, i, 0])
            lo_x.append(p_H[b - 1, i, 0])
            stance_z.append(np.mean(z[a:b, i]))
        for a in lo:
            later = td[td > a]
            if len(later):
                swing_h.append(np.max(z[a:later[0], i]))
        st = np.mean(stance_z) if stance_z else float("nan")
        legs[leg] = {
            "steps": int(len(td)), "period_s": T, "duty": duty,
            "stroke_mm": 1e3 * float(np.mean(strokes)) if strokes else float("nan"),
            "td_x_mm": 1e3 * float(np.mean(td_x)) if td_x else float("nan"),
            "lo_x_mm": 1e3 * float(np.mean(lo_x)) if lo_x else float("nan"),
            "y_mm": 1e3 * float(np.mean(p_H[c, i, 1])) if c.any() else float("nan"),
            "stance_z_mm": 1e3 * float(st),
            "swing_h_mm": 1e3 * float(np.mean(swing_h) - st) if swing_h and stance_z else float("nan"),
            "load_stance_Nm": {}, "phase": float("nan"),
        }
        if d.load is not None and c.any():
            ld = d.load[s][:, 3 * i:3 * i + 3]
            legs[leg]["load_stance_Nm"] = {k: float(np.mean(ld[c, n])) for n, k in enumerate(KINDS)}
    T_all = float(np.nanmedian(period_all)) if np.isfinite(period_all).any() else float("nan")
    for i, leg in enumerate(LEGS):
        td, _ = _edges(contact[:, i])
        if td_lf is None or len(td_lf) == 0 or len(td) == 0 or not np.isfinite(T_all):
            continue
        ph = []
        for a in td_lf:
            nxt = td[td >= a]
            if len(nxt):
                ph.append(((t[nxt[0]] - t[a]) / T_all) % 1.0)
        legs[leg]["phase"] = _circ_mean(np.array(ph))
    # mean stance height of each leg against the mean of all four (constant leg-length / calibration
    # error as seen by the kinematics; on a level floor all feet stand at the same height)
    zs = np.array([legs[leg]["stance_z_mm"] for leg in LEGS])
    for leg, v in zip(LEGS, zs - np.nanmean(zs)):
        legs[leg]["stance_z_rel_mm"] = float(v)
    joints = {}
    err = qt - q
    for n, name in enumerate(JOINTS):
        joints[name] = {
            "mean_deg": math.degrees(float(np.mean(q[:, n]))),
            "target_deg": math.degrees(float(np.mean(qt[:, n]))),
            "range_deg": math.degrees(float(np.ptp(np.percentile(q[:, n], [5, 95])))),
            "err_mean_deg": math.degrees(float(np.mean(err[:, n]))),
            "err_rms_deg": math.degrees(float(np.sqrt(np.mean(err[:, n] ** 2)))),
        }
        if d.load is not None:
            joints[name]["load_mean_Nm"] = float(np.mean(d.load[s][:, n]))
    return {"segment": seg.name(), "cmd": seg.cmd.tolist(), "t": [float(t[0]), float(t[-1])], "body": body,
            "legs": legs, "joints": joints, "period_s": T_all}


def asymmetry(m: dict) -> dict:
    """Left minus mirrored right (front pair, hind pair) and front minus hind, from gait_metrics."""
    L = m["legs"]
    out = {}
    for key in ("stroke_mm", "duty", "swing_h_mm", "stance_z_rel_mm", "td_x_mm", "lo_x_mm", "phase"):
        for a, b in PAIRS:
            va, vb = L[a][key], L[b][key]
            if key == "phase":
                diff = ((va - vb) % 1.0) - 0.5   # left / right of a trot are half a cycle apart: 0 = exact
            else:
                diff = va - vb
            out[f"{key} {a}-{b}"] = diff
        f = np.nanmean([L["LF"][key], L["RF"][key]]) if key != "phase" else float("nan")
        h = np.nanmean([L["LH"][key], L["RH"][key]]) if key != "phase" else float("nan")
        if key != "phase":
            out[f"{key} front-hind"] = f - h
    # foot width: left y minus mirrored right y (wider on the left > 0)
    for a, b in PAIRS:
        out[f"width_mm {a}+{b}"] = L[a]["y_mm"] + L[b]["y_mm"]
    J = m["joints"]
    for a, b in PAIRS:
        for k in KINDS:
            out[f"q_deg {a}_{k}-{b}_{k}m"] = J[f"{a}_{k}"]["mean_deg"] - MIRROR[k] * J[f"{b}_{k}"]["mean_deg"]
            out[f"err_deg {a}_{k}-{b}_{k}m"] = J[f"{a}_{k}"]["err_mean_deg"] - MIRROR[k] * J[f"{b}_{k}"]["err_mean_deg"]
    return out


# ----------------------------------------------------------------------------- standing
def stand_check(d: GaitData, i0: int = 0, i1: int | None = None) -> dict:
    """Standing still on a level floor (all feet down). Uses samples i0:i1."""
    s = slice(i0, i1)
    q, qt, R = d.q[s], d.q_target[s], d.R[s]
    p_B = feet_base(q).mean(0)                      # (4, 3)
    _, roll, pitch = yaw_roll_pitch(R)
    roll_imu, pitch_imu = math.degrees(float(np.mean(roll))), math.degrees(float(np.mean(pitch)))
    # plane through the four feet in the base frame: z = a + b x + c y (least squares);
    # the floor's normal in the base frame gives the body tilt as the kinematics see it
    A = np.c_[np.ones(4), p_B[:, 0], p_B[:, 1]]
    coef, *_ = np.linalg.lstsq(A, p_B[:, 2], rcond=None)
    resid = p_B[:, 2] - A @ coef
    # base tilted by roll/pitch -> floor seen from the base: dz/dx = tan(pitch)... (small angles)
    pitch_kin = math.degrees(math.atan(coef[1]))
    roll_kin = -math.degrees(math.atan(coef[2]))
    # twist: LF + RH - RF - LH (a plane has none); in mm, positive = LF/RH diagonal "longer"
    i = {leg: n for n, leg in enumerate(LEGS)}
    twist = 1e3 * float(-(p_B[i["LF"], 2] + p_B[i["RH"], 2] - p_B[i["RF"], 2] - p_B[i["LH"], 2]) / 4)
    p_H = heading_frame(R, feet_base(q)).mean(0)
    zrel = 1e3 * (p_H[:, 2] - p_H[:, 2].mean())
    out = {
        "duration_s": float(d.t[s][-1] - d.t[s][0]),
        "imu_roll_deg": roll_imu, "imu_pitch_deg": pitch_imu,
        "kin_roll_deg": roll_kin, "kin_pitch_deg": pitch_kin,
        "imu_minus_kin_roll_deg": roll_imu - roll_kin, "imu_minus_kin_pitch_deg": pitch_imu - pitch_kin,
        "twist_mm": twist, "plane_resid_mm": (1e3 * resid).tolist(),
        "foot_z_gravity_mm": {leg: float(v) for leg, v in zip(LEGS, zrel)},
        "base_height_mm": float(-1e3 * p_H[:, 2].mean()),
        "joints": {},
    }
    if d.gyro is not None:
        out["gyro_bias_dps"] = np.degrees(np.mean(d.gyro[s], axis=0)).tolist()
    for n, name in enumerate(JOINTS):
        j = {"q_deg": math.degrees(float(np.mean(q[:, n]))), "target_deg": math.degrees(float(np.mean(qt[:, n]))),
             "err_deg": math.degrees(float(np.mean(qt[:, n] - q[:, n])))}
        if d.load is not None:
            j["load_Nm"] = float(np.mean(d.load[s][:, n]))
        out["joints"][name] = j
    if d.load is not None:
        kfe = {leg: out["joints"][f"{leg}_KFE"]["load_Nm"] for leg in LEGS}
        hfe = {leg: out["joints"][f"{leg}_HFE"]["load_Nm"] for leg in LEGS}
        out["load_KFE_Nm"] = kfe
        out["load_HFE_Nm"] = hfe
        tot = {leg: abs(kfe[leg]) for leg in LEGS}
        m = np.mean(list(tot.values())) or 1.0
        out["load_diag_LF+RH_minus_RF+LH_pct"] = 100 * (tot["LF"] + tot["RH"] - tot["RF"] - tot["LH"]) / (4 * m)
        out["load_left_minus_right_pct"] = 100 * (tot["LF"] + tot["LH"] - tot["RF"] - tot["RH"]) / (4 * m)
    return out


def stand_window(d: GaitData, min_len: float = 3.0, settle: float = 2.0) -> tuple[int, int] | None:
    """Longest stretch without a command and (nearly) not moving: (i0, i1)."""
    still = np.linalg.norm(d.cmd, axis=1) < 1e-3
    if d.gyro is not None:
        g = np.linalg.norm(d.gyro, axis=1)
        still &= g < max(0.05, 3 * np.median(g))
    best, i, n = None, 0, len(still)
    while i < n:
        if not still[i]:
            i += 1
            continue
        j = i
        while j < n and still[j]:
            j += 1
        k0 = int(np.searchsorted(d.t, d.t[i] + settle))
        if k0 < j and d.t[j - 1] - d.t[k0] >= min_len and (best is None or j - k0 > best[1] - best[0]):
            best = (k0, j)
        i = j
    return best


# ----------------------------------------------------------------------------- sensitivity
def sensitivity(sim: dict, features=("yaw_per_m", "lateral_per_m")) -> dict:
    """From a perturbation run (all robots, same commands): per segment and per perturbation, the
    change of each feature against the clean robot, per unit of the error (deg or deg/s)."""
    labels = [str(x) for x in sim["labels"]]
    clean = from_sim(sim, 0)
    segs = segments(clean)
    base = [gait_metrics(clean, s) for s in segs]
    out = {"segments": [s.name() for s in segs], "clean": [{f: b["body"][f] for f in features} for b in base],
           "per_unit": {}}
    for r, lab in enumerate(labels[1:], start=1):
        d = from_sim(sim, r)
        kind, *v = lab.split(":")
        amount = float(v[-1])
        rows = []
        for s, b in zip(segs, base):
            if s.i1 > len(d.t):
                rows.append({f: float("nan") for f in features})
                continue
            m = gait_metrics(d, s)
            rows.append({f: (m["body"][f] - b["body"][f]) / amount for f in features})
        out["per_unit"][lab] = rows
    return out
