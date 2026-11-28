"""Web remote control on the robot: serves the phone app and bridges it to ROS 2.

    ros2 run mcdog_web web_node              # then open http://<robot>:8080

Publishes   /cmd_vel                (geometry_msgs/Twist)   joystick
            policy_node/emote       (std_msgs/String)       emote name
            policy_node/pose        (sensor_msgs/JointState) pose editor targets
Calls       policy_node/{stand,walk,sit,recover,stop} (std_srvs/Trigger)
            servo_bridge/estop (std_srvs/SetBool)   E-STOP straight at the servo driver
            policy_node/set_parameters  deploy (test settings: another walking policy, idle only)
            servo_bridge/set_parameters_atomically  pwm_kp, pwm_kd, pwm_backemf (test settings)
            odometry_node/reset (std_srvs/Trigger), odometry_node/set_parameters  *_scale (Go tab)
Subscribes  policy_node/mode, policy_node/policy (std_msgs/String), /joint_states, /diagnostics, /imu/data,
            /estop (std_msgs/Bool, latched), policy_node/deploy (std_msgs/String, latched),
            servo_bridge/pwm_gains (std_msgs/Float64MultiArray [kp, kd, backemf], latched),
            odometry_node/state (std_msgs/String, JSON): pose for the Go tab (closed-loop moves)
"""
from __future__ import annotations

import json
import math
import subprocess
import threading
import time

import numpy as np
import rclpy
from aiohttp import web
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters, SetParametersAtomically
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

from mcdog.config import load_config
from mcdog.emotes import Emote
from mcdog.policy import projected_gravity, quat_to_matrix, rpy_to_matrix
from mcdog.web.backend import Backend
from mcdog.web.server import make_app, web_config

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class RosBackend(Node, Backend):
    def __init__(self, cfg):
        Node.__init__(self, "web_node")
        self.cfg = cfg
        self.mode = "unknown"
        self.q: dict[str, float] = {}
        self.voltage: float | None = None
        self.max_temp: float | None = None
        self.temps: dict[str, float] = {}
        self.R_base_imu = rpy_to_matrix(cfg.raw["imu"].get("rpy", [0, 0, 0]))  # same as policy_node
        self.imu_state: dict | None = None
        self.imu_time = 0.0
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_emote = self.create_publisher(String, "policy_node/emote", 10)
        self.pub_pose = self.create_publisher(JointState, "policy_node/pose", 10)
        self.clients_ = {m: self.create_client(Trigger, f"policy_node/{m}")
                         for m in ("stand", "walk", "sit", "recover", "stop")}
        self.estop_cli = self.create_client(SetBool, "servo_bridge/estop")
        self.estop_on = False
        self.create_subscription(Bool, "/estop", self._on_estop, LATCHED)
        self.create_subscription(String, "policy_node/mode", self._on_mode, 10)
        self.walk_policy = None
        self.cmd = (0.0, 0.0, 0.0)      # last velocity command sent (status "command": the tracks record it)
        self.create_subscription(String, "policy_node/policy", self._on_policy, 10)
        self.create_subscription(JointState, "joint_states", self._on_joints, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/diagnostics", self._on_diag, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, qos_profile_sensor_data)
        self.deploy_path: str | None = None
        self.pwm_gains: dict[str, float] | None = None
        self.create_subscription(String, "policy_node/deploy", self._on_deploy, LATCHED)
        self.create_subscription(Float64MultiArray, "servo_bridge/pwm_gains", self._on_gains, LATCHED)
        self.policy_params = self.create_client(SetParameters, "policy_node/set_parameters")
        self.bridge_params = self.create_client(SetParametersAtomically, "servo_bridge/set_parameters_atomically")
        self.odom_state: dict | None = None
        self.odom_time = 0.0
        self.create_subscription(String, "odometry_node/state", self._on_odom, 10)
        self.odom_reset = self.create_client(Trigger, "odometry_node/reset")
        self.odom_params = self.create_client(SetParameters, "odometry_node/set_parameters")

    # ---------------------------------------------------------------- ROS in
    def _on_mode(self, msg: String):
        self.mode = msg.data

    def _on_policy(self, msg: String):
        self.walk_policy = msg.data

    def _on_deploy(self, msg: String):
        self.deploy_path = msg.data

    def _on_gains(self, msg: Float64MultiArray):
        if len(msg.data) >= 3:
            self.pwm_gains = {k: round(float(v), 4) for k, v in zip(("kp", "kd", "backemf"), msg.data)}

    def _on_estop(self, msg: Bool):
        self.estop_on = bool(msg.data)

    def _on_joints(self, msg: JointState):
        self.q.update(zip(msg.name, msg.position))

    def _on_imu(self, msg: Imu):
        o, w = msg.orientation, msg.angular_velocity
        R = quat_to_matrix([o.w, o.x, o.y, o.z]) @ self.R_base_imu.T   # world <- base
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
        yaw = math.atan2(R[1, 0], R[0, 0])
        gyro = self.R_base_imu @ np.array([w.x, w.y, w.z])
        self.imu_state = {"rpy": [roll, pitch, yaw], "gyro": gyro.tolist(),
                          "gravity": projected_gravity(R).tolist()}
        self.imu_time = time.monotonic()

    def _on_odom(self, msg: String):
        try:
            self.odom_state = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self.odom_time = time.monotonic()

    def _on_diag(self, msg: DiagnosticArray):
        volts, temps = [], []
        for st in msg.status:
            joint = st.name.rsplit("/", 1)[-1] if st.name.startswith("mcdog/servo/") else None
            for kv in st.values:
                try:
                    if kv.key == "voltage":
                        volts.append(float(kv.value))
                    elif kv.key == "temperature":
                        temps.append(float(kv.value))
                        if joint:
                            self.temps[joint] = float(kv.value)
                except ValueError:
                    pass
        if volts:
            self.voltage = min(volts)
        if temps:
            self.max_temp = max(temps)

    # ---------------------------------------------------------------- Backend
    def set_velocity(self, vx, vy, wz):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
        self.cmd = (float(vx), float(vy), float(wz))
        self.pub_cmd.publish(msg)

    @staticmethod
    def _call(cli, req, timeout: float = 2.0):
        done = threading.Event()
        fut = cli.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            return None
        return fut.result()

    def request(self, mode):
        cli = self.clients_[mode]
        if not cli.service_is_ready():
            return False, "policy_node is not running"
        res = self._call(cli, Trigger.Request())
        if res is None:
            return False, f"{mode}: no answer from policy_node"
        return bool(res.success), res.message

    def estop(self, on):
        """At the servo driver first (works with a hung policy_node), then policy_node stop."""
        if not self.estop_cli.service_is_ready():
            if not on:
                return False, "servo_bridge is not running"
            ok, text = self.request("stop")
            return ok, f"servo_bridge is not running - stop via policy_node: {text}"
        res = self._call(self.estop_cli, SetBool.Request(data=bool(on)), timeout=1.0)
        if on:
            self.request("stop")
        if res is None:
            return False, "E-STOP: no answer from servo_bridge"
        if on or res.success:
            self.estop_on = bool(on)
        return bool(res.success), res.message

    def estop_active(self):
        return self.estop_on

    def play_emote(self, emote: Emote):
        if self.pub_emote.get_subscription_count() == 0:
            return False, "policy_node is not running"
        self.pub_emote.publish(String(data=emote.name))
        return True, f"emote {emote.name} sent"

    def set_pose(self, targets):
        if self.pub_pose.get_subscription_count() == 0:
            return False, "policy_node is not running"
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(targets)
        msg.position = [float(v) for v in targets.values()]
        self.pub_pose.publish(msg)
        return True, "pose"

    def joint_temperatures(self):
        return dict(self.temps)

    def power_off(self):
        """Torque off (policy_node stop), then a clean shutdown a moment later, so the reply still
        reaches the phone. Needs passwordless sudo for systemctl (the Pi image has it)."""
        ok, text = self.request("stop")
        if not ok:
            self.get_logger().warn(f"power off: torque off failed ({text}), shutting down anyway")
        self.get_logger().warn("power off requested from the web app")
        threading.Timer(1.5, lambda: subprocess.run(["sudo", "-n", "systemctl", "poweroff"], check=False)).start()
        return True, "torque off, shutting down - unplug when the LED is red"

    def deploy(self):
        return self.deploy_path

    def set_deploy(self, path):
        if not self.policy_params.service_is_ready():
            return False, "policy_node is not running"
        req = SetParameters.Request(parameters=[Parameter(name="deploy", value=ParameterValue(
            type=ParameterType.PARAMETER_STRING, string_value=str(path)))])
        res = self._call(self.policy_params, req, timeout=15.0)   # loads the onnx
        if res is None:
            return False, "policy: no answer from policy_node"
        r = res.results[0]
        return (True, f"policy {path} loaded") if r.successful else (False, r.reason or "refused by policy_node")

    def gains(self):
        return dict(self.pwm_gains) if self.pwm_gains else None

    def set_gains(self, gains):
        if not self.bridge_params.service_is_ready():
            return False, "servo_bridge is not running (or not in PWM mode)"
        req = SetParametersAtomically.Request(parameters=[
            Parameter(name=f"pwm_{k}", value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))
            for k, v in gains.items()])
        res = self._call(self.bridge_params, req)
        if res is None:
            return False, "gains: no answer from servo_bridge"
        r = res.result
        if not r.successful:
            return False, r.reason or "refused by servo_bridge"
        return True, "gains set: " + ", ".join(f"{k} {v:g}" for k, v in gains.items())

    def imu(self):
        if self.imu_state is None:
            return None
        return {**self.imu_state, "age": round(time.monotonic() - self.imu_time, 3)}

    def odometry(self):
        if self.odom_state is None:
            return None
        return {**self.odom_state, "age": round(time.monotonic() - self.odom_time, 3)}

    def reset_odometry(self):
        if not self.odom_reset.service_is_ready():
            return False, "odometry_node is not running"
        res = self._call(self.odom_reset, Trigger.Request())
        if res is None:
            return False, "odometry reset: no answer from odometry_node"
        return bool(res.success), res.message

    def set_odometry_calibration(self, factors):
        if not self.odom_params.service_is_ready():
            return False, "odometry_node is not running"
        double = ParameterType.PARAMETER_DOUBLE
        req = SetParameters.Request(parameters=[
            Parameter(name=f"{k}_scale", value=ParameterValue(type=double, double_value=float(v)))
            for k, v in factors.items()])
        res = self._call(self.odom_params, req)
        if res is None:
            return False, "calibration: no answer from odometry_node"
        bad = [r.reason for r in res.results if not r.successful]
        if bad:
            return False, "; ".join(bad) or "refused by odometry_node"
        return True, "calibration " + ", ".join(f"{k} {v:g}" for k, v in factors.items()) + " (saved on the robot)"

    def status(self):
        return {"mode": self.mode, "voltage": self.voltage, "max_temperature": self.max_temp, "backend": "ros",
                "policy": self.walk_policy, "command": [round(c, 3) for c in self.cmd]}

    def joint_positions(self):
        return dict(self.q)


def main():
    rclpy.init()
    cfg = load_config()
    node = RosBackend(cfg)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    wcfg = web_config(cfg)
    node.get_logger().info(f"web control on http://{wcfg['host']}:{wcfg['port']}")
    try:
        web.run_app(make_app(node, cfg), host=wcfg["host"], port=int(wcfg["port"]), print=None)
    finally:
        node.set_velocity(0.0, 0.0, 0.0)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
