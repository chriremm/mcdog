#!/usr/bin/env python3
"""Record straight walking (or standing) for the gait-symmetry check (docs/gait-symmetry.md).

With the robot stack running (mcdog service), ROS sourced:

    source ~/mcdog/tools/ros_env.sh
    python3 tools/gait_symmetry_record.py --label stand --secs 20                 # standing still
    python3 tools/gait_symmetry_record.py --label fwd20 --drive 0.2 --secs 10     # drives itself
    python3 tools/gait_symmetry_record.py --label free --secs 60                  # you drive (remote)

Records everything a drift can come from, each message with its receive time (monotonic s):
/servo_bridge/actuator (every control cycle: joint target and angle, velocity, PWM duty, current),
/imu/data, /cmd_vel, policy_node/mode, odometry_node/state (leg odometry, stance feet), plus the
policy in use, git revision, config/calibration.yaml and the PWM gains. Writes
logs/gait_symmetry/<label>.npz (``--out`` for another folder) and prints the analysis.

``--drive VX`` sends the command itself (vy = wz = 0 exactly, no stick noise): it waits until the
robot is in walk mode (press Walk in the web app), ramps up in 0.5 s, holds VX for --secs, ramps
down and stops recording 2 s later. The web remote / gamepad must stay untouched meanwhile (they
publish /cmd_vel too). Ctrl+C sends zero and stops. The e-stop in the web app always works.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "python"))


def meta() -> dict:
    out = {"host": socket.gethostname(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    pol = Path.home() / "policies" / "current"
    out["policy"] = os.path.realpath(pol) if pol.exists() else ""
    for name, cmd in (("git", ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]),
                      ("git_branch", ["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"])):
        try:
            out[name] = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            out[name] = ""
    cal = REPO / "config" / "calibration.yaml"
    out["calibration_yaml"] = cal.read_text() if cal.exists() else ""
    odo = Path.home() / ".local" / "share" / "mcdog" / "odometry.yaml"
    out["odometry_yaml"] = odo.read_text() if odo.exists() else ""
    return out


class Recorder:
    def __init__(self, node, joint_names):
        from geometry_msgs.msg import Twist
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Float64MultiArray, String

        self.lock = threading.Lock()
        self.act, self.act_rx = [], []
        self.imu, self.imu_rx = [], []
        self.cmd, self.cmd_rx = [], []
        self.mode, self.mode_rx = [], []
        self.odo_xy, self.odo_yaw, self.odo_stance, self.odo_rx = [], [], [], []
        self.gains = []
        self.policy = ""
        self.current_mode = ""
        self.joint_names = joint_names
        node.create_subscription(Float64MultiArray, "servo_bridge/actuator", self.on_act, 200)
        node.create_subscription(Imu, "imu/data", self.on_imu, qos_profile_sensor_data)
        node.create_subscription(Twist, "cmd_vel", self.on_cmd, 50)
        node.create_subscription(String, "policy_node/mode", self.on_mode, 10)
        node.create_subscription(String, "odometry_node/state", self.on_odo, 50)
        node.create_subscription(String, "policy_node/policy", self.on_policy, 10)
        from rclpy.qos import DurabilityPolicy, QoSProfile

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Float64MultiArray, "servo_bridge/pwm_gains", self.on_gains, latched)

    def on_act(self, m):
        with self.lock:
            self.act.append(list(m.data))
            self.act_rx.append(time.monotonic())

    def on_imu(self, m):
        o, g, a = m.orientation, m.angular_velocity, m.linear_acceleration
        with self.lock:
            self.imu.append([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, o.w, o.x, o.y, o.z,
                             g.x, g.y, g.z, a.x, a.y, a.z])
            self.imu_rx.append(time.monotonic())

    def on_cmd(self, m):
        with self.lock:
            self.cmd.append([m.linear.x, m.linear.y, m.angular.z])
            self.cmd_rx.append(time.monotonic())

    def on_mode(self, m):
        with self.lock:
            if m.data != self.current_mode or not self.mode:   # 50 Hz: keep the changes only
                self.mode.append(m.data)
                self.mode_rx.append(time.monotonic())
            self.current_mode = m.data

    def on_policy(self, m):
        self.policy = m.data

    def on_gains(self, m):
        self.gains = list(m.data)

    def on_odo(self, m):
        try:
            s = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self.odo_xy.append([s.get("x", 0.0), s.get("y", 0.0)])
            self.odo_yaw.append(s.get("yaw", 0.0))
            self.odo_stance.append(",".join(s.get("stance", [])))
            self.odo_rx.append(time.monotonic())

    def arrays(self) -> dict:
        with self.lock:
            f = lambda v, w: np.array(v, float).reshape(-1, w) if v else np.zeros((0, w))  # noqa: E731
            return {
                "act": np.array(self.act, float), "act_rx": np.array(self.act_rx),
                "imu": f(self.imu, 11), "imu_rx": np.array(self.imu_rx),
                "cmd": f(self.cmd, 3), "cmd_rx": np.array(self.cmd_rx),
                "mode": np.array(self.mode, dtype="U16"), "mode_rx": np.array(self.mode_rx),
                "odo_xy": f(self.odo_xy, 2), "odo_yaw": np.array(self.odo_yaw, float),
                "odo_stance": np.array(self.odo_stance, dtype="U16"), "odo_rx": np.array(self.odo_rx),
                "pwm_gains": np.array(self.gains, float), "joint_names": np.array(self.joint_names),
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="e.g. stand, fwd20, back15")
    ap.add_argument("--secs", type=float, default=20.0, help="recording (with --drive: holding the command) s")
    ap.add_argument("--drive", type=float, default=None, metavar="VX", help="send vx (m/s) itself, vy = wz = 0")
    ap.add_argument("--vy", type=float, default=0.0, help="--drive: lateral command (default 0)")
    ap.add_argument("--wz", type=float, default=0.0, help="--drive: turn command (default 0)")
    ap.add_argument("--wait", type=float, default=60.0, help="--drive: s to wait for walk mode")
    ap.add_argument("--out", default=str(REPO / "logs" / "gait_symmetry"))
    ap.add_argument("--note", default="", help="free text stored with the recording (floor, battery ...)")
    ap.add_argument("--no-analysis", action="store_true")
    args = ap.parse_args()
    if args.drive is not None and abs(args.drive) > 0.45:
        raise SystemExit("--drive: |vx| <= 0.45 m/s")

    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    from mcdog.config import load_config

    cfg = load_config(None)
    joint_names = [j.name for j in cfg.joints]
    rclpy.init()
    node = Node("gait_symmetry_record")
    rec = Recorder(node, joint_names)
    pub = node.create_publisher(Twist, "cmd_vel", 10)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()

    def send(vx, vy=0.0, wz=0.0):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(vx), float(vy), float(wz)
        pub.publish(m)

    info = meta()
    info.update({"label": args.label, "note": args.note, "drive": args.drive, "vy": args.vy, "wz": args.wz,
                 "secs": args.secs})
    t_start = time.monotonic()
    try:
        t_disc = time.monotonic() + 8.0   # DDS discovery takes 1-3 s
        while not (rec.act and rec.imu and rec.current_mode) and time.monotonic() < t_disc:
            time.sleep(0.05)
        if not rec.act:
            print("WARNING: no /servo_bridge/actuator - is the robot stack running? (PWM mode only)",
                  file=sys.stderr)
        if args.drive is None:
            print(f"recording {args.secs:.0f} s (mode: {rec.current_mode or '?'}) - Ctrl+C stops early")
            time.sleep(args.secs)
        else:
            t_end = time.monotonic() + args.wait
            if rec.current_mode != "walk":
                print(f"waiting for walk mode (press Walk in the web app), now: {rec.current_mode or '?'}")
            while rec.current_mode != "walk":
                if time.monotonic() > t_end:
                    raise SystemExit("no walk mode - nothing sent")
                time.sleep(0.05)
            time.sleep(1.5)   # the robot settles into its stepping-in-place
            print(f"driving vx {args.drive:+.2f} vy {args.vy:+.2f} wz {args.wz:+.2f} for {args.secs:.1f} s")
            ramp, hold = 0.5, args.secs
            t0 = time.monotonic()
            while True:
                t = time.monotonic() - t0
                if t > 2 * ramp + hold or rec.current_mode != "walk":
                    break
                a = min(1.0, t / ramp, max(0.0, (2 * ramp + hold - t) / ramp))
                send(a * args.drive, a * args.vy, a * args.wz)
                time.sleep(0.05)
            if rec.current_mode != "walk":
                print(f"mode changed to {rec.current_mode!r} - stopped driving")
            for _ in range(40):       # 2 s of zero: the robot steps in place, recording continues
                send(0.0)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if args.drive is not None:
            for _ in range(5):
                send(0.0)
                time.sleep(0.02)
    info["duration"] = time.monotonic() - t_start
    info["policy_topic"] = rec.policy
    data = rec.arrays()
    ex.shutdown()
    spin.join(timeout=2.0)
    node.destroy_node()
    rclpy.shutdown()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.label.replace(' ', '_')}.npz"
    if path.exists():
        path = out / f"{path.stem}_{time.strftime('%H%M%S')}.npz"
    np.savez_compressed(path, label=np.array(args.label), policy=np.array(info["policy"]),
                        git=np.array(info.get("git", "")), meta_json=np.array(json.dumps(info)), **data)
    n_act, n_imu = len(data["act"]), len(data["imu"])
    dur = info["duration"]
    print(f"wrote {path}: {dur:.1f} s, actuator {n_act} ({n_act / max(dur, 1e-3):.0f}/s), "
          f"imu {n_imu} ({n_imu / max(dur, 1e-3):.0f}/s), cmd {len(data['cmd'])}, odometry {len(data['odo_xy'])}")
    if n_act < 100 or n_imu < 100:
        raise SystemExit("too few samples - nothing to analyse")
    if not args.no_analysis:
        what = "stand" if args.drive is None and not (np.abs(data["cmd"]).sum() > 0 if len(data["cmd"]) else False) \
            else "robot"
        subprocess.run([sys.executable, str(HERE / "gait_symmetry.py"), what, str(path)])


if __name__ == "__main__":
    main()
