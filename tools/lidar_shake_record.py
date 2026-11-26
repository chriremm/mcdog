#!/usr/bin/env python3
"""Record the IMU while the robot walks and judge whether a 2D LiDAR would cope (docs/lidar-shake-test.md).

With the robot stack running (mcdog service, ROS sourced), walk the robot with the web remote:

    source ~/mcdog/tools/ros_env.sh
    python3 tools/lidar_shake_record.py --label walk_slow --secs 40
    python3 tools/lidar_shake_record.py --label walk_slow_cam --secs 40 --camera /dev/video0

Without the stack (e.g. carry the robot by hand), read the BNO055 directly: ``--direct``.

Records /imu/data (stamp of the read, quaternion, gyro, accel) plus the latest /cmd_vel to
tools/lidar_shake/<label>.csv, prints the analysis (mcdog.lidar_shake) and appends one summary row
to tools/lidar_shake/summary.csv. ``--camera`` records the camera in parallel (MJPEG copied as it
comes, no re-encoding) with ffmpeg to tools/lidar_shake/<label>.mkv, to look at motion blur.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

from mcdog import lidar_shake  # noqa: E402

OUT = HERE / "lidar_shake"


def record_ros(secs: float) -> list[list[float]]:
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    rclpy.init()
    node = Node("lidar_shake_record")
    rows, cmd = [], [0.0, 0.0, 0.0]

    def on_imu(m: Imu):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        o, g, a = m.orientation, m.angular_velocity, m.linear_acceleration
        rows.append([t, o.w, o.x, o.y, o.z, g.x, g.y, g.z, a.x, a.y, a.z, *cmd])

    def on_cmd(m: Twist):
        cmd[:] = [m.linear.x, m.linear.y, m.angular.z]

    node.create_subscription(Imu, "imu/data", on_imu, qos_profile_sensor_data)
    node.create_subscription(Twist, "cmd_vel", on_cmd, 10)
    t_end = time.monotonic() + secs
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.02)
    node.destroy_node()
    rclpy.shutdown()
    return rows


def record_direct(secs: float, rate: float) -> list[list[float]]:
    from mcdog.bno055 import ImuReader, open_from_config
    from mcdog.config import load_config

    imu = load_config(None).raw["imu"]
    reader = ImuReader(lambda: open_from_config(imu), rate=rate,
                       log=lambda level, m: print(f"[{level}] {m}", file=sys.stderr)).start()
    rows, last = [], None
    t_end = time.monotonic() + secs + 1.5
    time.sleep(1.5)   # fusion start-up
    while time.monotonic() < t_end:
        s = reader.latest()
        if s is not None and s.t != last:
            last = s.t
            rows.append([s.t, *s.quat_wxyz, *s.gyro, *s.accel, 0.0, 0.0, 0.0])
        time.sleep(0.5 / rate)
    reader.stop()
    return rows


def start_camera(dev: str, path: Path, secs: float, size: str, fps: int):
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found (sudo apt install ffmpeg) - recording without camera", file=sys.stderr)
        return None
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "v4l2", "-input_format", "mjpeg", "-video_size", size,
           "-framerate", str(fps), "-i", dev, "-t", f"{secs:.1f}", "-c", "copy", str(path)]
    return subprocess.Popen(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="e.g. stand, walk_slow, walk_fast, turn")
    ap.add_argument("--secs", type=float, default=40.0)
    ap.add_argument("--direct", action="store_true", help="read the BNO055 directly (robot stack NOT running)")
    ap.add_argument("--rate", type=float, default=100.0, help="--direct only: read rate, Hz")
    ap.add_argument("--camera", default="", help="also record this camera, e.g. /dev/video0")
    ap.add_argument("--camera-size", default="640x480")
    ap.add_argument("--camera-fps", type=int, default=90)
    ap.add_argument("--height", type=float, default=lidar_shake.Params.height, help="LiDAR scan plane height, m")
    ap.add_argument("--scan-hz", type=float, default=lidar_shake.Params.scan_hz)
    ap.add_argument("--walking-only", action="store_true", help="analyze only while a velocity is commanded")
    args = ap.parse_args()

    label = args.label.replace(" ", "_")
    OUT.mkdir(exist_ok=True)
    cam = start_camera(args.camera, OUT / f"{label}.mkv", args.secs, args.camera_size, args.camera_fps) \
        if args.camera else None
    print(f"recording {args.secs:.0f} s - walk the robot now (web remote), Ctrl+C stops early")
    try:
        rows = record_direct(args.secs, args.rate) if args.direct else record_ros(args.secs)
    except KeyboardInterrupt:
        rows = []
    if cam is not None:
        cam.wait(timeout=10)
    if len(rows) < 100:
        raise SystemExit(f"only {len(rows)} IMU samples - is the robot stack running (or use --direct)?")
    path = OUT / f"{label}.csv"
    lidar_shake.write_csv(path, rows)
    prm = lidar_shake.Params(height=args.height, scan_hz=args.scan_hz, walking_only=args.walking_only, skip=1.0)
    r = lidar_shake.analyze(lidar_shake.load_csv(path), prm)
    print(lidar_shake.format_report(r, label))
    print(f"\nraw data: {path}" + (f", video: {OUT / (label + '.mkv')}" if cam is not None else ""))
    (OUT / f"{label}.json").write_text(json.dumps(r, indent=1))
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), label=label, secs=round(r["analyzed_secs"], 1),
               rate_hz=round(r["timing"]["rate_hz"]), verdict=r["verdict"],
               **{k: round(c["value"], 2) for k, c in r["checks"].items()},
               roll_swing=round(r["roll_pp95_deg"], 1), pitch_swing=round(r["pitch_pp95_deg"], 1),
               gait_hz=round(r["spectrum"]["pitch_peak_hz"], 2))
    summary = OUT / "summary.csv"
    new = not summary.exists()
    with summary.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
