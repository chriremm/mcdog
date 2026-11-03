"""Web remote control on the robot: serves the phone app and bridges it to ROS 2.

    ros2 run mcdog_web web_node              # then open http://<robot>:8080

Publishes   /cmd_vel                (geometry_msgs/Twist)   joystick
            policy_node/emote       (std_msgs/String)       emote name
            policy_node/pose        (sensor_msgs/JointState) pose editor targets
Calls       policy_node/{stand,walk,sit,stop} (std_srvs/Trigger)
Subscribes  policy_node/mode (std_msgs/String), /joint_states, /diagnostics
"""
from __future__ import annotations

import threading

import rclpy
from aiohttp import web
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Twist
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from mcdog.config import load_config
from mcdog.emotes import Emote
from mcdog.web.backend import Backend
from mcdog.web.server import make_app, web_config


class RosBackend(Node, Backend):
    def __init__(self, cfg):
        Node.__init__(self, "web_node")
        self.cfg = cfg
        self.mode = "unknown"
        self.q: dict[str, float] = {}
        self.voltage: float | None = None
        self.max_temp: float | None = None
        self.temps: dict[str, float] = {}
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_emote = self.create_publisher(String, "policy_node/emote", 10)
        self.pub_pose = self.create_publisher(JointState, "policy_node/pose", 10)
        self.clients_ = {m: self.create_client(Trigger, f"policy_node/{m}") for m in ("stand", "walk", "sit", "stop")}
        self.create_subscription(String, "policy_node/mode", self._on_mode, 10)
        self.create_subscription(JointState, "joint_states", self._on_joints, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/diagnostics", self._on_diag, 10)

    # ---------------------------------------------------------------- ROS in
    def _on_mode(self, msg: String):
        self.mode = msg.data

    def _on_joints(self, msg: JointState):
        self.q.update(zip(msg.name, msg.position))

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
        self.pub_cmd.publish(msg)

    def request(self, mode):
        cli = self.clients_[mode]
        if not cli.service_is_ready():
            return False, "policy_node is not running"
        done = threading.Event()
        fut = cli.call_async(Trigger.Request())
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(2.0):
            return False, f"{mode}: no answer from policy_node"
        res = fut.result()
        return bool(res.success), res.message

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

    def status(self):
        return {"mode": self.mode, "voltage": self.voltage, "max_temperature": self.max_temp, "backend": "ros"}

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
