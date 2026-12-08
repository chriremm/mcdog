#!/usr/bin/env python3
"""Record a SLAM dataset on the robot: camera + IMU + leg odometry in one folder (docs/camera.md).

With the robot stack and the camera service running, walk the robot with the web remote:

    source ~/mcdog/tools/ros_env.sh
    python3 tools/slam_record.py --label kitchen_loop --secs 90

Writes ~/slam_data/<date>_<label>/ in the EuRoC layout that ORB-SLAM3, OpenVINS tools and Kalibr
know:

    mav0/cam0/data/<ns>.jpg, mav0/cam0/data.csv   every camera frame (written by mcdog-camera)
    mav0/imu0/data.csv                            /imu/data: gyro rad/s, accel m/s^2 (with gravity)
    mav0/odom/data.csv                            /odom: leg odometry x, y, yaw (for comparison / scale)
    mav0/cmd/data.csv                             /cmd_vel
    info.json                                     what was recorded, rates, gaps

All stamps are wall-clock nanoseconds (the camera's kernel capture time, the IMU's read time).
Copy it to the PC (rsync -a mcdog@mcdog.local:slam_data/ ~/slam_data/) and run
tools/slam_dataset.py there.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def camera(url: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="run")
    ap.add_argument("--secs", type=float, default=60.0, help="length; Ctrl+C stops earlier")
    ap.add_argument("--out", default="~/slam_data")
    ap.add_argument("--camera-url", default="http://localhost:8081")
    ap.add_argument("--no-camera", action="store_true", help="IMU and odometry only")
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    root = Path(args.out).expanduser() / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.label.replace(' ', '_')}"
    for d in ("imu0", "odom", "cmd"):
        (root / "mav0" / d).mkdir(parents=True, exist_ok=True)
    imu_f = open(root / "mav0/imu0/data.csv", "w")  # noqa: SIM115
    imu_f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
    odom_f = open(root / "mav0/odom/data.csv", "w")  # noqa: SIM115
    odom_f.write("#timestamp [ns],x [m],y [m],yaw [rad],vx [m s^-1],vy [m s^-1],wz [rad s^-1]\n")
    cmd_f = open(root / "mav0/cmd/data.csv", "w")  # noqa: SIM115
    cmd_f.write("#timestamp [ns],vx [m s^-1],vy [m s^-1],wz [rad s^-1]\n")
    n = {"imu": 0, "odom": 0, "cmd": 0}
    imu_t: list[int] = []

    def ns(stamp) -> int:
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def on_imu(m: Imu):
        t = ns(m.header.stamp)
        g, a = m.angular_velocity, m.linear_acceleration
        imu_f.write(f"{t},{g.x:.6f},{g.y:.6f},{g.z:.6f},{a.x:.5f},{a.y:.5f},{a.z:.5f}\n")
        n["imu"] += 1
        imu_t.append(t)

    def on_odom(m: Odometry):
        import math
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        p, v, w = m.pose.pose.position, m.twist.twist.linear, m.twist.twist.angular
        odom_f.write(f"{ns(m.header.stamp)},{p.x:.5f},{p.y:.5f},{yaw:.5f},{v.x:.4f},{v.y:.4f},{w.z:.4f}\n")
        n["odom"] += 1

    def on_cmd(m: Twist):
        cmd_f.write(f"{time.time_ns()},{m.linear.x:.4f},{m.linear.y:.4f},{m.angular.z:.4f}\n")
        n["cmd"] += 1

    rclpy.init()
    node = Node("slam_record")
    node.create_subscription(Imu, "imu/data", on_imu, qos_profile_sensor_data)
    node.create_subscription(Odometry, "odom", on_odom, 10)
    node.create_subscription(Twist, "cmd_vel", on_cmd, 10)

    cam = None
    if not args.no_camera:
        try:
            cam = camera(args.camera_url, "/record/start", {"dir": str(root)})
            if not cam.get("ok"):
                raise SystemExit(f"camera: {cam.get('msg')}")
        except OSError as e:
            raise SystemExit(f"camera service not reachable at {args.camera_url} ({e}); "
                             "sudo systemctl start mcdog-camera, or --no-camera") from e
    print(f"recording {args.secs:.0f} s to {root} - walk the robot now, Ctrl+C stops early")
    print("tip: start and end standing still for 3 s, and move slowly at first (VIO needs to initialize)")
    t_end = time.monotonic() + args.secs
    try:
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    cam_info = camera(args.camera_url, "/record/stop") if cam else None
    node.destroy_node()
    rclpy.shutdown()
    for f in (imu_f, odom_f, cmd_f):
        f.close()

    gaps = [b - a for a, b in zip(imu_t, imu_t[1:])]
    dur = (imu_t[-1] - imu_t[0]) / 1e9 if len(imu_t) > 1 else 0.0
    info = {"label": args.label, "seconds": round(dur, 1), "imu_samples": n["imu"],
            "imu_rate_hz": round((len(imu_t) - 1) / dur, 1) if dur else None,
            "imu_max_gap_ms": round(max(gaps) / 1e6, 1) if gaps else None,
            "odom_samples": n["odom"], "cmd_samples": n["cmd"], "camera": cam_info}
    (root / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    if n["imu"] < 100:
        print("too few IMU samples - is the robot stack running?", file=sys.stderr)


if __name__ == "__main__":
    main()
