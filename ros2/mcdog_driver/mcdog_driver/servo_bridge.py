"""Servo bus <-> ROS 2.

Publishes   /joint_states            sensor_msgs/JointState  (rad, rad/s, N*m estimated)
            /diagnostics             diagnostic_msgs/DiagnosticArray (1 Hz: voltage, temperature, errors)
Subscribes  /joint_commands          sensor_msgs/JointState  (name + position targets in rad)
            /estop                   std_msgs/Bool           (latched e-stop state, transient local)
Services    ~/enable                 std_srvs/SetBool        (torque on / off)
            ~/estop                  std_srvs/SetBool        (true: E-STOP, false: release)

Safety: targets are clamped to the URDF limits; commands older than
``safety.command_timeout`` are not repeated (the servos hold the last goal);
over-temperature switches the torque off. ``virtual:=true`` runs against
simulated servos, handy for testing the whole stack on a laptop.

E-STOP: ``~/estop true`` switches the torque off here, at the last node before the servos,
so it works even when policy_node hangs. It stays latched: commands and ``~/enable true``
are refused until ``~/estop false``; after the release the torque is still off (Stand again).
"""
from __future__ import annotations

import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from mcdog.config import load_config
from mcdog.servo import Robot, ServoBus
from mcdog.servo.temperature import TemperatureFilter
from mcdog.servo.virtual import VirtualSerial, VirtualServo

# late subscribers (web app, policy_node restarted) get the current e-stop state at once
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class ServoBridge(Node):
    def __init__(self):
        super().__init__("servo_bridge")
        self.declare_parameter("config", "")
        self.declare_parameter("calibration", "")
        self.declare_parameter("port", "")
        self.declare_parameter("virtual", False)
        self.declare_parameter("rate", 0.0)
        self.declare_parameter("torque_limit", 1.0)

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cfg = load_config(p("config") or None, p("calibration") or None)
        if not self.cfg.is_calibrated and not p("virtual"):
            self.get_logger().warn(f"no calibration in {self.cfg.calibration_path} - run `mcdog-servo calibrate`")
        if p("virtual"):
            bus = ServoBus(VirtualSerial([VirtualServo(j.id) for j in self.cfg.joints]), timeout=0.01)
        else:
            bus = ServoBus(p("port") or self.cfg.bus["port"], int(self.cfg.bus["baudrate"]),
                           float(self.cfg.bus.get("timeout", 0.02)))
        self.robot = Robot(self.cfg, bus)
        self.robot.supply = None  # voltage goes to /diagnostics
        self.robot.torque(False)
        self.robot.set_torque_limit(float(p("torque_limit")))
        self.robot.set_profile(0, 0)

        self.enabled = False
        self.estop = False
        self.estop_torque_off = True   # False: the torque-off write of an e-stop failed, retry
        self.targets: dict[str, float] = {}
        self.target_stamp = 0.0
        self.bus_errors = 0
        self.last_state = None
        self.temp_filter = TemperatureFilter()  # median: Present_Temperature has single glitches
        self.temperature = None
        self.safety = self.cfg.safety

        self.pub_js = self.create_publisher(JointState, "joint_states", qos_profile_sensor_data)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_subscription(JointState, "joint_commands", self.on_command, qos_profile_sensor_data)
        self.create_service(SetBool, "~/enable", self.on_enable)
        self.create_service(SetBool, "~/estop", self.on_estop)
        self.pub_estop = self.create_publisher(Bool, "/estop", LATCHED)
        self.pub_estop.publish(Bool(data=False))
        rate = float(p("rate")) or float(self.cfg.raw["control"]["bus_rate"])
        self.create_timer(1.0 / rate, self.step)
        self.create_timer(1.0, self.publish_diagnostics)
        self.get_logger().info(f"{len(self.cfg.joints)} servos at {rate:.0f} Hz, torque OFF")

    # ------------------------------------------------------------------ callbacks
    def on_enable(self, req: SetBool.Request, resp: SetBool.Response):
        if req.data and self.estop:
            resp.success, resp.message = False, "E-STOP active - release it first"
            self.get_logger().warn(resp.message)
            return resp
        try:
            self.robot.torque(req.data)
            self.enabled = req.data
            self.targets = {}
            resp.success, resp.message = True, f"torque {'on' if req.data else 'off'}"
        except Exception as e:  # noqa: BLE001
            resp.success, resp.message = False, str(e)
        self.get_logger().info(resp.message)
        return resp

    def on_estop(self, req: SetBool.Request, resp: SetBool.Response):
        if req.data:
            self.estop, self.enabled, self.targets = True, False, {}
            self._estop_torque_off()
            resp.message = "E-STOP: torque off" + ("" if self.estop_torque_off else " (bus error, retrying)")
            self.get_logger().error(resp.message)
        else:
            was = self.estop
            self.estop = False
            resp.message = "E-STOP released, torque stays off - Stand to continue" if was else "no E-STOP active"
            self.get_logger().warn(resp.message)
        resp.success = True
        self.pub_estop.publish(Bool(data=self.estop))
        return resp

    def _estop_torque_off(self) -> None:
        try:
            self.robot.torque(False)
            self.estop_torque_off = True
        except Exception as e:  # noqa: BLE001
            self.estop_torque_off = False
            self.get_logger().error(f"E-STOP torque off failed: {e} - retrying", throttle_duration_sec=1.0)

    def on_command(self, msg: JointState):
        if len(msg.name) != len(msg.position):
            self.get_logger().warn("joint_commands: name and position length differ", throttle_duration_sec=2.0)
            return
        self.targets.update(zip(msg.name, msg.position))
        self.target_stamp = time.monotonic()

    def step(self):
        if self.estop and not self.estop_torque_off:
            self._estop_torque_off()
        try:
            s = self.robot.read_state()
            if self.enabled and self.targets and time.monotonic() - self.target_stamp < self.safety["command_timeout"]:
                self.robot.command(self.targets)
            self.bus_errors = 0
        except Exception as e:  # noqa: BLE001
            self.bus_errors += 1
            self.get_logger().error(f"bus error: {e}", throttle_duration_sec=1.0)
            return
        self.last_state = s
        self.temperature = self.temp_filter.update(s.temperature)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = s.names
        msg.position, msg.velocity, msg.effort = s.position.tolist(), s.velocity.tolist(), s.effort.tolist()
        self.pub_js.publish(msg)

        temp = self.temperature
        if self.enabled and self.temp_filter.full and temp.max() >= self.safety["max_temperature"]:
            hot = [f"{n} {t:.0f} C" for n, t in zip(s.names, temp) if t >= self.safety["max_temperature"]]
            self.get_logger().error(f"over temperature on {hot} - torque OFF")
            self.robot.torque(False)
            self.enabled = False

    def publish_diagnostics(self):
        s, temp = self.last_state, self.temperature
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        if s is None:
            st = DiagnosticStatus(name="mcdog/servo_bus", level=DiagnosticStatus.ERROR, message="no data")
            arr.status.append(st)
        else:
            for i, n in enumerate(s.names):
                level, msg = DiagnosticStatus.OK, "ok"
                if temp[i] >= self.safety["max_temperature"] - 5:
                    level, msg = DiagnosticStatus.WARN, "hot"
                if s.voltage[i] <= self.safety["min_voltage"]:
                    level, msg = DiagnosticStatus.ERROR, "low voltage - charge the battery"
                err = self.robot.bus.last_errors.get(self.cfg.joint(n).id)
                if err:
                    level, msg = DiagnosticStatus.ERROR, f"servo error {err!r}"
                arr.status.append(DiagnosticStatus(
                    name=f"mcdog/servo/{n}", level=level, message=msg, hardware_id=f"sts3215-id{self.cfg.joint(n).id}",
                    values=[KeyValue(key="voltage", value=f"{s.voltage[i]:.1f}"),
                            KeyValue(key="temperature", value=f"{temp[i]:.0f}"),
                            KeyValue(key="torque_enabled", value=str(self.enabled))]))
        self.pub_diag.publish(arr)

    def shutdown(self):
        try:
            self.robot.torque(False)
            self.robot.bus.close()
        except Exception:  # noqa: BLE001
            pass


def main():
    rclpy.init()
    node = ServoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
