"""Gamepad buttons -> policy_node mode services.

Default mapping (Xbox layout as reported by joy_node on Linux):
    A = stand   B = walk   X = sit   Y = STOP (torque off)
    both bumpers = E-STOP (servo_bridge/estop, latched: release it in the web app or with
                   ros2 service call /servo_bridge/estop std_srvs/srv/SetBool "{data: false}")
Velocity comes from teleop_twist_joy (see mcdog_bringup/config/teleop.yaml).
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_srvs.srv import SetBool, Trigger


class JoyModes(Node):
    def __init__(self):
        super().__init__("joy_modes")
        self.declare_parameter("button_stand", 0)
        self.declare_parameter("button_walk", 1)
        self.declare_parameter("button_sit", 2)
        self.declare_parameter("button_stop", 3)
        self.declare_parameter("buttons_estop", [4, 5])
        self.clients_ = {n: self.create_client(Trigger, f"policy_node/{n}") for n in ("stand", "walk", "sit", "stop")}
        self.estop_cli = self.create_client(SetBool, "servo_bridge/estop")
        self.prev: list[int] = []
        self.create_subscription(Joy, "joy", self.on_joy, 10)

    def on_joy(self, msg: Joy):
        pressed = [b and not (self.prev[i] if i < len(self.prev) else 0) for i, b in enumerate(msg.buttons)]
        self.prev = list(msg.buttons)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        estop = p("buttons_estop")
        if (estop and all(i < len(msg.buttons) and msg.buttons[i] for i in estop)
                and any(pressed[i] for i in estop)):  # once per press, not at the joy rate
            if self.estop_cli.service_is_ready():
                self.estop_cli.call_async(SetBool.Request(data=True))
                self.get_logger().error("E-STOP")
            else:
                self.get_logger().error("servo_bridge/estop not available")
            self.call("stop")  # also when the bridge is gone: torque off via policy_node
            return
        for name in ("stop", "sit", "walk", "stand"):
            i = p(f"button_{name}")
            if i < len(pressed) and pressed[i]:
                self.call(name)
                return

    def call(self, name: str):
        cli = self.clients_[name]
        if not cli.service_is_ready():
            self.get_logger().warn(f"policy_node/{name} not available")
            return
        cli.call_async(Trigger.Request())
        self.get_logger().info(name)


def main():
    rclpy.init()
    node = JoyModes()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
