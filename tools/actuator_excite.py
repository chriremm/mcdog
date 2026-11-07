#!/usr/bin/env python3
"""Recordings for the actuator model / network (Hwangbo et al. 2019), servos in PWM mode.

Run on the Pi with the mcdog service RUNNING (control.mode: pwm) and ROS sourced:

    python3 tools/actuator_excite.py air      # robot HELD UP / on a box, legs free   (~2.5 min)
    python3 tools/actuator_excite.py stand    # on the floor: body up/down, sway      (~1.5 min)
    python3 tools/actuator_excite.py walk     # on the floor, ~1.5 m free around it   (~2 min)
    python3 tools/actuator_excite.py updown   # on the floor: stand up / sit down 4x  (~1 min)

Each phase records its own bag ~/bags/actuator_<date>_<phase> (MCAP) with
/servo_bridge/actuator (every control cycle: q_target, q, qd, duty, current per joint, see
servo_bridge.py), /joint_commands, /joint_states, /servo_bridge/duty, /imu/data, /cmd_vel,
/policy_node/mode, /diagnostics. Ctrl-C stops the motion, switches the torque off (air) or
sits down (floor) and closes the bag.

air:   the servo bridge only (policy_node stays idle): all 12 joints around the stand pose,
       log chirp 0.2 -> 6 Hz, random steps, multi-sine, each leg with its own phase.
stand: policy_node pose mode (rate limited 1.5 rad/s): body height and side sway at
       0.2-1 Hz, the legs carry the robot.
walk:  policy_node walk with a /cmd_vel program, forward and back balance out.
updown: stand / sit cycles (policy_node).
"""
from __future__ import annotations

import argparse
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mcdog.config import load_config  # noqa: E402

TOPICS = ["/servo_bridge/actuator", "/joint_commands", "/joint_states", "/servo_bridge/duty", "/imu/data",
          "/cmd_vel", "/policy_node/mode", "/diagnostics"]
AMP = {"HAA": math.radians(8), "HFE": math.radians(20), "KFE": math.radians(25)}  # air
LEG_PHASE = {"LF": 0.0, "RF": 0.5 * math.pi, "LH": math.pi, "RH": 1.5 * math.pi}


class Exciter(Node):
    def __init__(self):
        super().__init__("actuator_excite")
        self.cfg = load_config(None)
        self.names = [j.name for j in self.cfg.joints]
        self.stand = np.array([self.cfg.pose("stand")[n] for n in self.names])
        self.crouch = np.array([self.cfg.pose("crouch")[n] for n in self.names])
        self.pub_cmd = self.create_publisher(JointState, "joint_commands", qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(JointState, "policy_node/pose", 10)
        self.pub_vel = self.create_publisher(Twist, "cmd_vel", 10)
        self.q = None
        self.ts = 1.0  # --time-scale: shorter phases for a dry run
        self.create_subscription(JointState, "joint_states", self._on_js, qos_profile_sensor_data)

    def _on_js(self, m):
        self.q = np.array([dict(zip(m.name, m.position))[n] for n in self.names])

    def spin_for(self, sec: float):
        t = time.monotonic() + sec
        while time.monotonic() < t:
            rclpy.spin_once(self, timeout_sec=0.005)

    def call(self, srv: str, kind=Trigger, data=None) -> str:
        c = self.create_client(kind, srv)
        if not c.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"service {srv} not available - is the mcdog service running?")
        f = c.call_async(SetBool.Request(data=data) if kind is SetBool else Trigger.Request())
        rclpy.spin_until_future_complete(self, f, timeout_sec=5)
        r = f.result()
        msg = r.message if r else "no answer"
        print(f"  {srv}: {msg}", flush=True)
        if r is not None and not r.success:
            raise RuntimeError(f"{srv} refused: {msg}")
        return msg

    def wait_state(self):
        t = time.monotonic() + 10
        while self.q is None and time.monotonic() < t:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.q is None:
            raise RuntimeError("no /joint_states")

    # ------------------------------------------------------------------ phases
    def air(self):
        """Servo bridge directly: torque on, ramp to stand, excite around it, torque off."""
        self.wait_state()
        amp = np.array([AMP[n.split("_")[1]] for n in self.names])
        phase = np.array([LEG_PHASE[n.split("_")[0]] for n in self.names])
        rng = np.random.default_rng(0)
        self.call("servo_bridge/enable", SetBool, True)
        q0 = self.q.copy()
        next_step, step_q = 0.0, np.zeros(12)
        segments = [("ramp", 3.0), ("chirp", 50.0), ("steps", 45.0), ("multisine", 45.0)]
        try:
            for name, dur in segments:
                dur *= self.ts
                print(f"  air: {name} {dur:.0f} s", flush=True)
                ts = time.monotonic()
                while (t := time.monotonic() - ts) < dur:
                    if name == "ramp":
                        target = q0 + min(1.0, t / dur) * (self.stand - q0)
                    elif name == "chirp":  # log sweep 0.2 -> 6 Hz, amplitude falls with frequency
                        f0, f1 = 0.2, 6.0
                        k = math.log(f1 / f0) / dur
                        ph = 2 * math.pi * f0 * (math.exp(k * t) - 1) / k
                        f = f0 * math.exp(k * t)
                        target = self.stand + amp * min(1.0, 1.5 / f) * np.sin(ph + phase)
                    elif name == "steps":
                        if t >= next_step:
                            step_q = amp * rng.uniform(-1, 1, 12)
                            next_step = t + rng.uniform(0.25, 1.0)
                        target = self.stand + step_q
                    else:  # multisine 0.5, 1.3, 2.9 Hz
                        target = self.stand + amp * (0.5 * np.sin(2 * math.pi * 0.5 * t + phase)
                                                     + 0.3 * np.sin(2 * math.pi * 1.3 * t + 2 * phase)
                                                     + 0.2 * np.sin(2 * math.pi * 2.9 * t + 3 * phase))
                    self.pub_cmd.publish(JointState(name=self.names, position=target.tolist()))
                    self.spin_for(0.01)
                if name == "steps":
                    next_step = 0.0
        finally:
            self.call("servo_bridge/enable", SetBool, False)

    def stand_phase(self):
        self.call("policy_node/stand")
        self.spin_for(4.0)
        mid = 0.5 * (self.stand + self.crouch)
        hfe = np.array([n.endswith("HFE") for n in self.names], float)
        kfe = np.array([n.endswith("KFE") for n in self.names], float)
        haa = np.array([n.endswith("HAA") for n in self.names], float)
        try:
            for f, dur in ((0.2, 20.0), (0.5, 16.0), (1.0, 12.0)):
                dur *= self.ts
                print(f"  stand: height + sway at {f} Hz, {dur:.0f} s", flush=True)
                ts = time.monotonic()
                while (t := time.monotonic() - ts) < dur:
                    h = 0.5 + 0.5 * math.sin(2 * math.pi * f * t)          # 0 = stand, 1 = halfway down
                    pose = self.stand + h * (mid - self.stand) * (hfe + kfe)
                    pose = pose + haa * math.radians(6) * math.sin(2 * math.pi * 0.6 * f * t)
                    self.pub_pose.publish(JointState(name=self.names, position=pose.tolist()))
                    self.spin_for(0.02)
        finally:
            self.call("policy_node/stand")
            self.spin_for(2.0)

    def walk(self):
        self.call("policy_node/stand")
        self.spin_for(4.0)
        self.call("policy_node/walk")
        self.spin_for(2.0)
        prog = [(0.10, 0, 0), (-0.10, 0, 0), (0.20, 0, 0), (-0.20, 0, 0), (0.30, 0, 0), (-0.20, 0, 0),
                (0, 0.12, 0), (0, -0.12, 0), (0, 0, 0.6), (0, 0, -0.6), (0.15, 0, 0.4), (-0.15, 0, -0.4)]
        try:
            for vx, vy, wz in prog:
                print(f"  walk: cmd ({vx:+.2f}, {vy:+.2f}, {wz:+.2f}) 4 s, then 2 s stand still", flush=True)
                for cmd, dur in (((vx, vy, wz), 4.0 * self.ts), ((0.0, 0.0, 0.0), 2.0 * self.ts)):
                    ts = time.monotonic()
                    while time.monotonic() - ts < dur:
                        m = Twist()
                        m.linear.x, m.linear.y, m.angular.z = (float(c) for c in cmd)  # ROS wants floats
                        self.pub_vel.publish(m)
                        self.spin_for(0.05)
        finally:
            self.pub_vel.publish(Twist())
            self.call("policy_node/stand")
            self.spin_for(2.0)

    def updown(self):
        try:
            for k in range(4):
                print(f"  updown {k + 1}/4", flush=True)
                self.call("policy_node/stand")
                self.spin_for(5.0)
                self.call("policy_node/sit")
                self.spin_for(5.0)
        finally:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["air", "stand", "walk", "updown"])
    ap.add_argument("--no-bag", action="store_true")
    ap.add_argument("--time-scale", type=float, default=1.0, help="dry run: e.g. 0.1")
    args = ap.parse_args()
    out = Path.home() / "bags" / f"actuator_{time.strftime('%Y%m%d_%H%M%S')}_{args.phase}"
    out.parent.mkdir(exist_ok=True)
    bag = None
    if not args.no_bag:
        bag = subprocess.Popen(["ros2", "bag", "record", "-s", "mcap", "-o", str(out), *TOPICS],
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        time.sleep(3.0)  # discovery
        print(f"recording {out}", flush=True)
    rclpy.init()
    node = Exciter()
    node.ts = args.time_scale
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        {"air": node.air, "stand": node.stand_phase, "walk": node.walk, "updown": node.updown}[args.phase]()
        print("done", flush=True)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
        if args.phase == "air":
            node.call("servo_bridge/enable", SetBool, False)
        else:
            node.pub_vel.publish(Twist())
            node.call("policy_node/sit")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        if bag is not None:
            time.sleep(1.0)
            bag.send_signal(signal.SIGINT)
            bag.wait(timeout=20)
            print(f"bag closed: {out}", flush=True)


if __name__ == "__main__":
    main()
