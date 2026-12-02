#!/usr/bin/env python3
"""Check a dataset from tools/slam_record.py and prepare it for SLAM / calibration on the PC (docs/camera.md).

    python3 tools/slam_dataset.py check   ~/slam_data/2026-12-02_..._kitchen_loop
    python3 tools/slam_dataset.py orbslam ~/slam_data/...    # PNGs + times.txt for ORB-SLAM3 (EuRoC examples)
    python3 tools/slam_dataset.py kalibr  ~/slam_data/...    # folder for kalibr_bagcreater
    python3 tools/slam_dataset.py frames  ~/slam_data/... --out frames/ --every 3   # plain image folder (DPVO)

check: camera fps and dropped frames, IMU rate and gaps, how much IMU covers the frames, motion
blur estimate (sharpness of a few frames), still phases at start/end (VIO initialization).
Needs numpy and opencv-python (pip install opencv-python) for the image steps.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def cam_frames(root: Path) -> list[tuple[int, str]]:
    out = []
    for ln in (root / "mav0/cam0/data.csv").read_text().splitlines():
        if ln and not ln.startswith("#"):
            t, name = ln.split(",")[:2]
            out.append((int(t), name.strip()))
    return out


def check(root: Path) -> dict:
    frames = cam_frames(root)
    t_cam = np.array([t for t, _ in frames], dtype=np.int64)
    imu = np.loadtxt(root / "mav0/imu0/data.csv", delimiter=",", comments="#", ndmin=2)
    t_imu = imu[:, 0].astype(np.int64)
    out: dict = {"frames": len(frames)}
    if len(t_cam) > 1:
        dt = np.diff(t_cam) / 1e6
        out.update(cam_fps=round(1000 / np.median(dt), 1), cam_seconds=round((t_cam[-1] - t_cam[0]) / 1e9, 1),
                   cam_gaps_over_1_5x=int(np.sum(dt > 1.5 * np.median(dt))), cam_max_gap_ms=round(dt.max(), 1))
    if len(t_imu) > 1:
        di = np.diff(t_imu) / 1e6
        out.update(imu_hz=round(1000 / np.median(di), 1), imu_max_gap_ms=round(di.max(), 1),
                   imu_gaps_over_20ms=int(np.sum(di > 20)), imu_nonmonotonic=int(np.sum(di <= 0)))
        inside = (t_cam >= t_imu[0]) & (t_cam <= t_imu[-1])
        out["frames_inside_imu"] = int(inside.sum())
        # still phases: gyro norm below 0.05 rad/s and accel norm close to g
        g = np.linalg.norm(imu[:, 1:4], axis=1)
        a = np.linalg.norm(imu[:, 4:7], axis=1)
        still = (g < 0.05) & (np.abs(a - 9.81) < 0.4)
        t0 = (t_imu - t_imu[0]) / 1e9
        moving = np.flatnonzero(~still)
        out["still_at_start_s"] = round(t0[moving[0]], 1) if len(moving) else round(t0[-1], 1)
        out["still_at_end_s"] = round(t0[-1] - t0[moving[-1]], 1) if len(moving) else 0.0
        out["accel_norm_mean"] = round(float(a.mean()), 2)
        out["gyro_max_dps"] = round(float(np.degrees(g.max())), 1)
    try:
        import cv2
        idx = np.linspace(0, len(frames) - 1, min(20, len(frames))).astype(int) if frames else []
        sharp = []
        for i in idx:
            img = cv2.imread(str(root / "mav0/cam0/data" / frames[i][1]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                sharp.append(float(cv2.Laplacian(img, cv2.CV_64F).var()))
        if sharp:
            out["sharpness_median"] = round(float(np.median(sharp)), 1)   # < ~50: blurry for feature tracking
            out["sharpness_min"] = round(min(sharp), 1)
    except ImportError:
        out["sharpness_median"] = "pip install opencv-python"
    return out


def orbslam(root: Path) -> None:
    """mav0/cam0/data/<ns>.png next to the JPEGs and times.txt (frames inside the IMU range only):
    ./Examples/Monocular-Inertial/mono_inertial_euroc Vocabulary/ORBvoc.txt mcdog.yaml <root> <root>/times.txt"""
    import cv2
    imu = np.loadtxt(root / "mav0/imu0/data.csv", delimiter=",", comments="#", ndmin=2)
    lo, hi = imu[0, 0] + 0.1e9, imu[-1, 0] - 0.1e9
    times = []
    for t, name in cam_frames(root):
        if not lo <= t <= hi:
            continue
        png = root / "mav0/cam0/data" / f"{t}.png"
        if not png.exists():
            img = cv2.imread(str(root / "mav0/cam0/data" / name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            cv2.imwrite(str(png), img)
        times.append(t)
    (root / "times.txt").write_text("".join(f"{t}\n" for t in times))
    print(f"{len(times)} frames -> {root / 'times.txt'}")


def kalibr(root: Path) -> None:
    """<root>/kalibr/cam0/<ns>.png + imu0.csv, then (Kalibr docker):
    kalibr_bagcreater --folder <root>/kalibr --output-bag kalib.bag"""
    import cv2
    out = root / "kalibr"
    (out / "cam0").mkdir(parents=True, exist_ok=True)
    for t, name in cam_frames(root):
        img = cv2.imread(str(root / "mav0/cam0/data" / name), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            cv2.imwrite(str(out / "cam0" / f"{t}.png"), img)
    shutil.copy(root / "mav0/imu0/data.csv", out / "imu0.csv")
    print(f"-> {out}")


def frames(root: Path, out: Path, every: int) -> None:
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, (t, name) in enumerate(cam_frames(root)):
        if i % every:
            continue
        img = cv2.imread(str(root / "mav0/cam0/data" / name))
        if img is not None:
            cv2.imwrite(str(out / f"{t}.png"), img)
            n += 1
    print(f"{n} frames -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check", "orbslam", "kalibr", "frames"])
    ap.add_argument("dir")
    ap.add_argument("--out", default="frames")
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.dir).expanduser()
    if args.cmd == "check":
        print(json.dumps(check(root), indent=1))
    elif args.cmd == "orbslam":
        orbslam(root)
    elif args.cmd == "kalibr":
        kalibr(root)
    else:
        frames(root, Path(args.out), args.every)


if __name__ == "__main__":
    main()
