"""Is the body calm enough for a 2D LiDAR? Analysis of an IMU recording made while walking.

A cheap 2D LiDAR (LD19, RPLidar C1: 6-10 scans/s, no motion compensation) assumes its scan plane
stays horizontal and still during a scan. On a walking robot it does not. Three things matter:

* **Tilt** of the scan plane against its mean attitude. Mounted ``height`` above the floor, a scan
  plane tilted by ``a`` meets the floor ``height / tan(a)`` away (the 360 deg scan always has a
  downward side): it then reports floor as an obstacle, or misses a table top on the other side.
* **Yaw wobble within one scan** (``1/scan_hz`` s): the scan is smeared sideways by
  ``distance * dyaw``. A steady turn is left out (smoothed over ``smooth_s``); SLAM sees that as
  odometry. Only the shaking on top of it distorts the scan.
* **Tilt change within one scan** (shown, not judged): the points of one scan come from slightly
  different planes. They stay within the tilt band, so the tilt check already covers it.

``tools/lidar_shake_record.py`` records the IMU (``/imu/data``) while the robot walks and calls
:func:`analyze`. Thresholds and how to read the result: docs/lidar-shake-test.md.

    python -m mcdog.lidar_shake tools/lidar_shake/walk_*.csv --height 0.20 --scan-hz 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COLUMNS = ["t", "qw", "qx", "qy", "qz", "gx", "gy", "gz", "ax", "ay", "az", "vx", "vy", "wz"]
LIGHTS = ("GREEN", "YELLOW", "RED")


@dataclass
class Thresholds:
    """(green up to, yellow up to); above that red. See docs/lidar-shake-test.md for the reasoning."""
    tilt_p95_deg: tuple[float, float] = (3.0, 6.0)
    floor_hit_pct: tuple[float, float] = (5.0, 20.0)       # % of time the floor is in range somewhere
    yaw_wobble_p95_deg: tuple[float, float] = (1.5, 4.0)    # per scan


@dataclass
class Params:
    height: float = 0.20          # m, scan plane above the floor
    scan_hz: float = 10.0         # LiDAR scan rate
    max_range: float = 4.0        # m, distances that matter in a flat (room size)
    distances: tuple[float, ...] = (2.0, 3.0, 4.0)
    ref_distance: float = 3.0     # m, where the per-scan smear is given in cm
    smooth_s: float = 1.0         # s, slower yaw motion counts as intended turning
    fs: float = 100.0             # Hz, the recording is resampled to this grid
    walking_only: bool = False    # keep only samples with a non-zero velocity command
    skip: float = 0.0             # s cut at the start and the end
    thresholds: Thresholds = field(default_factory=Thresholds)


# ------------------------------------------------------------------------------------------ I/O

def write_csv(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([f"{v:.6f}" if i == 0 else f"{v:.5g}" for i, v in enumerate(r)])


def load_csv(path) -> dict[str, np.ndarray]:
    with Path(path).open() as f:
        r = csv.reader(f)
        head = next(r)
        data = np.array([[float(v) for v in row] for row in r if row], float).reshape(-1, len(head))
    d = {k: data[:, i] for i, k in enumerate(head)}
    for k in ("vx", "vy", "wz"):
        d.setdefault(k, np.zeros(len(data)))
    return d


# ------------------------------------------------------------------------------------- geometry

def up_in_body(q_wxyz: np.ndarray) -> np.ndarray:
    """World up (+z) expressed in the body frame, for body->world quaternions (N, 4)."""
    w, x, y, z = (q_wxyz[:, i] for i in range(4))
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], 1)
    return up / np.linalg.norm(up, axis=1, keepdims=True)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0))


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.copy()
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def _light(value: float, limits: tuple[float, float]) -> str:
    return LIGHTS[0] if value <= limits[0] else LIGHTS[1] if value <= limits[1] else LIGHTS[2]


def _p(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


# ------------------------------------------------------------------------------------- analysis

def resample(d: dict[str, np.ndarray], fs: float) -> tuple[dict[str, np.ndarray], dict]:
    """Uniform time grid (the IMU publishes with jitter and the odd gap). Returns data + timing."""
    t = d["t"]
    order = np.argsort(t)
    t = t[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t = t[keep]
    if len(t) < 10:
        raise ValueError(f"only {len(t)} IMU samples - too short to analyze")
    dt = np.diff(t)
    timing = dict(samples=len(t), secs=float(t[-1] - t[0]), rate_hz=float((len(t) - 1) / (t[-1] - t[0])),
                  max_gap_s=float(dt.max()), gaps_over_50ms=int((dt > 0.05).sum()))
    tg = np.arange(t[0], t[-1], 1.0 / fs)
    out = {"t": tg}
    for k, v in d.items():
        if k != "t":
            out[k] = np.interp(tg, t, v[order][keep])
    q = np.stack([out[k] for k in ("qw", "qx", "qy", "qz")], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i, k in enumerate(("qw", "qx", "qy", "qz")):
        out[k] = q[:, i]
    return out, timing


def spectrum_peak(x: np.ndarray, fs: float, fmin: float = 0.3) -> tuple[float, float]:
    """Dominant frequency (Hz) of x and the share of its power above 5 Hz (servo buzz, not gait)."""
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = f >= fmin
    if not band.any() or p[band].sum() == 0:
        return float("nan"), 0.0
    peak = float(f[band][np.argmax(p[band])])
    return peak, float(p[f > 5.0].sum() / p[band].sum())


def analyze(d: dict[str, np.ndarray], prm: Params | None = None) -> dict:
    prm = prm or Params()
    g, timing = resample(d, prm.fs)
    fs = prm.fs
    mask = np.ones(len(g["t"]), bool)
    if prm.skip > 0:
        mask &= (g["t"] >= g["t"][0] + prm.skip) & (g["t"] <= g["t"][-1] - prm.skip)
    if prm.walking_only:
        moving = (np.abs(g["vx"]) > 0.02) | (np.abs(g["vy"]) > 0.02) | (np.abs(g["wz"]) > 0.05)
        mask &= moving
    if mask.sum() < fs:   # under a second left
        raise ValueError("less than 1 s of data left after --skip / --walking-only "
                         "(no cmd_vel recorded? then leave out --walking-only)")

    up = up_in_body(np.stack([g[k] for k in ("qw", "qx", "qy", "qz")], 1))
    ref = up[mask].mean(0)
    ref /= np.linalg.norm(ref)
    tilt = np.degrees(_angle(up, ref))                         # scan plane against its mean attitude
    roll = np.degrees(np.arctan2(up[:, 1], up[:, 2]))
    pitch = np.degrees(-np.arcsin(np.clip(up[:, 0], -1, 1)))
    roll_dev, pitch_dev = roll - np.median(roll[mask]), pitch - np.median(pitch[mask])

    # floor in range: tilt above atan(height / max_range)
    floor_limit = math.degrees(math.atan2(prm.height, prm.max_range))
    tm = tilt[mask]
    floor_range = prm.height / np.tan(np.radians(np.maximum(tm, 1e-6)))
    plane_dev_cm = {f"{dist:g}m": 100 * dist * math.tan(math.radians(_p(tm, 95))) for dist in prm.distances}

    # per-scan motion: yaw from the gyro (z of the body, fine for small tilts)
    n_scan = max(1, round(fs / prm.scan_hz))
    yaw = np.cumsum(g["gz"]) / fs
    dyaw = np.degrees(yaw[n_scan:] - yaw[:-n_scan])
    turn = np.degrees(_moving_average(g["gz"], max(1, round(prm.smooth_s * fs)))) * n_scan / fs
    wobble = np.abs(dyaw - turn[:-n_scan])
    dtilt = np.degrees(_angle(up[n_scan:], up[:-n_scan]))
    win = mask[n_scan:] & mask[:-n_scan]
    wob, dti = wobble[win], dtilt[win]

    gyro_rms = {k: float(np.degrees(np.sqrt(np.mean(g[k][mask] ** 2)))) for k in ("gx", "gy", "gz")}
    acc = np.stack([g[k] for k in ("ax", "ay", "az")], 1)
    acc_hp = acc - np.stack([_moving_average(acc[:, i], max(1, round(0.1 * fs))) for i in range(3)], 1)
    peak_roll, hf_roll = spectrum_peak(roll_dev[mask], fs)
    peak_pitch, hf_pitch = spectrum_peak(pitch_dev[mask], fs)

    th = prm.thresholds
    floor_pct = 100.0 * float((tm > floor_limit).mean())
    checks = {
        "tilt_p95_deg": (_p(tm, 95), th.tilt_p95_deg),
        "floor_hit_pct": (floor_pct, th.floor_hit_pct),
        "yaw_wobble_p95_deg": (_p(wob, 95), th.yaw_wobble_p95_deg),
    }
    lights = {k: _light(v, lim) for k, (v, lim) in checks.items()}
    overall = max(lights.values(), key=LIGHTS.index)
    return dict(
        params=dict(height=prm.height, scan_hz=prm.scan_hz, max_range=prm.max_range, fs=fs,
                    walking_only=prm.walking_only, skip=prm.skip),
        timing=timing, analyzed_secs=float(mask.sum() / fs),
        tilt=dict(p50=_p(tm, 50), p95=_p(tm, 95), p99=_p(tm, 99), max=float(tm.max()),
                  pct_over={f"{a}deg": 100.0 * float((tm > a).mean()) for a in (2, 3, 5, 8)}),
        roll_pp95_deg=float(_p(roll_dev[mask], 97.5) - _p(roll_dev[mask], 2.5)),
        pitch_pp95_deg=float(_p(pitch_dev[mask], 97.5) - _p(pitch_dev[mask], 2.5)),
        floor=dict(limit_deg=floor_limit, pct_in_range=floor_pct, p05_distance_m=_p(floor_range, 5),
                   plane_height_dev_p95_cm=plane_dev_cm),
        per_scan=dict(yaw_wobble_p50_deg=_p(wob, 50), yaw_wobble_p95_deg=_p(wob, 95),
                      smear_p95_cm=100 * prm.ref_distance * math.radians(_p(wob, 95)),
                      tilt_change_p95_deg=_p(dti, 95),
                      tilt_smear_p95_cm=100 * prm.ref_distance * math.radians(_p(dti, 95)),
                      ref_distance_m=prm.ref_distance),
        gyro_rms_deg_s=gyro_rms,
        accel_vibration_rms=float(np.sqrt(np.mean(np.sum(acc_hp[mask] ** 2, 1)))),
        spectrum=dict(roll_peak_hz=peak_roll, pitch_peak_hz=peak_pitch,
                      roll_power_over_5hz=hf_roll, pitch_power_over_5hz=hf_pitch),
        checks={k: dict(value=v, green_max=lim[0], yellow_max=lim[1], light=lights[k])
                for k, (v, lim) in checks.items()},
        verdict=overall,
    )


# --------------------------------------------------------------------------------------- report

ADVICE = {
    "GREEN": "Calm enough: a 2D LiDAR rigidly mounted level on the body should work (slam_toolbox / Cartographer).",
    "YELLOW": "Usable with care: mount the LiDAR soft (rubber dampers), slightly higher, filter floor points "
              "(range/height filter), and map while walking slowly or by stop-and-scan.",
    "RED": "Too restless for a plain 2D LiDAR: scans will show floor and smear. Fix the gait first, "
           "use stop-and-scan, a gimbal/damped mount, or an IMU-deskewing 3D/tilt-aware SLAM.",
}


def format_report(r: dict, label: str = "") -> str:
    p, t, ti, fl, ps = r["params"], r["timing"], r["tilt"], r["floor"], r["per_scan"]
    sp = r["spectrum"]
    lines = [
        f"LiDAR shake test {label}".rstrip(),
        f"  data      {t['samples']} samples, {t['secs']:.1f} s at {t['rate_hz']:.0f} Hz,"
        f" analyzed {r['analyzed_secs']:.1f} s,"
        f" max gap {1000 * t['max_gap_s']:.0f} ms ({t['gaps_over_50ms']} gaps > 50 ms)",
        f"  setup     scan plane {100 * p['height']:.0f} cm above the floor, {p['scan_hz']:g} Hz scans,"
        f" room range {p['max_range']:g} m",
        f"  tilt      p50 {ti['p50']:.1f}  p95 {ti['p95']:.1f}  p99 {ti['p99']:.1f}  max {ti['max']:.1f} deg;"
        " time over " + ", ".join(f"{k.replace('deg', '')} deg: {v:.0f}%" for k, v in ti["pct_over"].items()),
        f"            roll swing {r['roll_pp95_deg']:.1f} deg, pitch swing {r['pitch_pp95_deg']:.1f} deg (95% band);"
        f" dominant {sp['roll_peak_hz']:.1f} / {sp['pitch_peak_hz']:.1f} Hz",
        f"  floor     seen within {p['max_range']:g} m {fl['pct_in_range']:.0f}% of the time"
        f" (tilt > {fl['limit_deg']:.1f} deg); 5% of the time closer than {fl['p05_distance_m']:.1f} m",
        "            scan plane off by (p95) " + ", ".join(f"{v:.0f} cm at {k}" for k, v in
                                                       fl["plane_height_dev_p95_cm"].items()),
        f"  per scan  yaw wobble p50 {ps['yaw_wobble_p50_deg']:.2f} / p95 {ps['yaw_wobble_p95_deg']:.2f} deg"
        f" = {ps['smear_p95_cm']:.0f} cm sideways at {ps['ref_distance_m']:g} m;"
        f" tilt change p95 {ps['tilt_change_p95_deg']:.2f} deg = {ps['tilt_smear_p95_cm']:.0f} cm",
        "  gyro rms  " + "  ".join(f"{k[1]} {v:.0f}" for k, v in r["gyro_rms_deg_s"].items()) + " deg/s;"
        f" vibration {r['accel_vibration_rms']:.2f} m/s^2 rms (fast part, > ~5 Hz)",
        "",
    ]
    for k, c in r["checks"].items():
        lines.append(f"  [{c['light']:6}] {k:22} {c['value']:7.2f}   (green <= {c['green_max']:g}, "
                     f"yellow <= {c['yellow_max']:g})")
    lines += ["", f"  VERDICT: {r['verdict']} - {ADVICE[r['verdict']]}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Analyze an IMU recording for 2D-LiDAR suitability")
    ap.add_argument("csv", nargs="+", help="recording(s) from tools/lidar_shake_record.py")
    ap.add_argument("--height", type=float, default=Params.height, help="scan plane above the floor, m")
    ap.add_argument("--scan-hz", type=float, default=Params.scan_hz, help="LiDAR scan rate (LD19 10, C1 ~8)")
    ap.add_argument("--max-range", type=float, default=Params.max_range, help="distances that matter, m")
    ap.add_argument("--walking-only", action="store_true", help="only samples with a velocity command")
    ap.add_argument("--skip", type=float, default=0.0, help="seconds to drop at start and end")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args(argv)
    prm = Params(height=a.height, scan_hz=a.scan_hz, max_range=a.max_range, walking_only=a.walking_only,
                 skip=a.skip)
    for path in a.csv:
        r = analyze(load_csv(path), prm)
        print(json.dumps(r, indent=1) if a.json else format_report(r, Path(path).stem))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

