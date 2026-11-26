"""Leg odometry: where the robot walked, from the joint encoders and the IMU (no camera).

    ros2 run mcdog_control odometry_node          # started by robot.launch.py

Subscribes  /joint_states     (sensor_msgs/JointState)   every sample is one odometry step
            /imu/data         (sensor_msgs/Imu)          tilt (stance feet in the gravity frame) + yaw
            policy_node/mode  (std_msgs/String)          integrates only while "walk"
            /cmd_vel          (geometry_msgs/Twist)      integrated as well, for comparison
Publishes   /odom             (nav_msgs/Odometry)        frame odom -> base_link
            TF odom -> base_link                         (publish_tf)
            ~/state           (std_msgs/String, JSON)    mcdog.odometry.LegOdometry.state() + "stamp",
                                                         for the web app (unwrapped yaw, stance feet, ...)
Services    ~/reset           (std_srvs/Trigger)         pose back to 0 (where the robot is now)

Parameters  forward_scale, lateral_scale, yaw_scale: calibration (settable at runtime, the web app's
                Go tab does it); every change is written to calibration_file and loaded on the
                next start (it wins over odometry.calibration in config/robot.yaml)
            calibration_file (default $MCDOG_ODOMETRY or ~/.local/share/mcdog/odometry.yaml)
            source (legs | cmd), yaw_source (imu | legs), contact_band (m), max_stance:
                defaults from odometry: in config/robot.yaml
            imu_timeout (s): older IMU data -> no tilt compensation, heading from the feet
            publish_tf, state_rate (Hz)
How it works and how to calibrate: docs/odometry.md.
"""
from __future__ import annotations

import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from mcdog.config import load_config
from mcdog.odometry import LEGS, SCALE_RANGE, LegOdometry, load_calibration, save_calibration
from mcdog.policy import quat_to_matrix, rpy_to_matrix

SCALES = {"forward_scale": "forward", "lateral_scale": "lateral", "yaw_scale": "yaw"}


class OdometryNode(Node):
    def __init__(self):
        super().__init__("odometry_node")
        self.declare_parameter("config", "")
        self.declare_parameter("calibration_file", "")
        cfg = load_config(self.get_parameter("config").value or None)
        o = cfg.raw.get("odometry") or {}
        self.cal_path = self.get_parameter("calibration_file").value or None
        try:
            cal = load_calibration(cfg.raw, self.cal_path)
        except (ValueError, OSError) as e:
            self.get_logger().error(f"odometry calibration file: {e} - using config/robot.yaml")
            cal = load_calibration(cfg.raw, "/nonexistent")
        self.declare_parameter("source", str(o.get("source", "legs")))
        self.declare_parameter("yaw_source", str(o.get("yaw_source", "imu")))
        self.declare_parameter("contact_band", float(o.get("contact_band", 0.012)))
        self.declare_parameter("max_stance", int(o.get("max_stance", 2)))
        self.declare_parameter("imu_timeout", 0.2)
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("state_rate", 25.0)
        for name, key in SCALES.items():
            self.declare_parameter(name, float(getattr(cal, key)))
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        self.odo = LegOdometry.from_config(cfg.raw, calibration=cal, source=p("source"), yaw_source=p("yaw_source"),
                                           contact_band=p("contact_band"), max_stance=p("max_stance"))
        self.joints = [f"{leg}_{k}" for leg in LEGS for k in ("HAA", "HFE", "KFE")]
        self.R_base_imu = rpy_to_matrix(cfg.raw["imu"].get("rpy", [0, 0, 0]))
        self.R = None
        self.imu_t = -math.inf
        self.mode = ""
        self.cmd = np.zeros(3)
        self.cmd_t = -math.inf
        self.q: dict[str, float] = {}
        self.add_on_set_parameters_callback(self._on_params)

        self.create_subscription(JointState, "joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(Imu, "imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(String, "policy_node/mode", self.on_mode, 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.pub_odom = self.create_publisher(Odometry, "odom", 10)
        self.pub_state = self.create_publisher(String, "~/state", 10)
        self.tf = None
        if p("publish_tf"):
            from tf2_ros import TransformBroadcaster

            self.tf = TransformBroadcaster(self)
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.create_timer(1.0 / float(p("state_rate")), self.publish)
        self.get_logger().info(f"leg odometry: source {self.odo.source}, yaw from {self.odo.yaw_source}, "
                               f"calibration {self.odo.cal.to_dict()}")

    # ------------------------------------------------------------------ inputs
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, msg: Imu):
        o = msg.orientation
        self.R = quat_to_matrix([o.w, o.x, o.y, o.z]) @ self.R_base_imu.T
        self.imu_t = self.now()

    def on_mode(self, msg: String):
        self.mode = msg.data

    def on_cmd(self, msg: Twist):
        self.cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.cmd_t = self.now()

    def on_joints(self, msg: JointState):
        self.q.update(zip(msg.name, msg.position))
        if any(j not in self.q for j in self.joints):
            return
        t = self.now()
        R = self.R if t - self.imu_t < self.get_parameter("imu_timeout").value else None
        cmd = self.cmd if t - self.cmd_t < 0.5 else np.zeros(3)
        self.odo.update(t, self.q, R, active=self.mode == "walk", cmd=cmd)

    def on_reset(self, _req, resp):
        self.odo.reset()
        resp.success, resp.message = True, "odometry reset: the robot is at x 0, y 0, heading 0"
        self.get_logger().info(resp.message)
        return resp

    def _on_params(self, params) -> SetParametersResult:
        want = {SCALES[prm.name]: float(prm.value) for prm in params if prm.name in SCALES}
        if not want:
            return SetParametersResult(successful=True)
        try:
            cal = self.odo.cal.updated(want)
        except ValueError as e:
            return SetParametersResult(successful=False, reason=f"{e} (allowed {SCALE_RANGE})")
        self.odo.cal = cal
        try:
            path = save_calibration(cal, self.cal_path)
            self.get_logger().info(f"odometry calibration {cal.to_dict()} -> {path}")
        except OSError as e:
            self.get_logger().error(f"odometry calibration set, but not saved: {e}")
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ output
    def publish(self):
        o = self.odo
        stamp = self.get_clock().now().to_msg()
        st = o.state()
        st["stamp"] = self.now()
        self.pub_state.publish(String(data=json.dumps(st)))
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x, msg.pose.pose.position.y = o.x, o.y
        # full orientation: odometry yaw, tilt from the IMU
        roll = pitch = 0.0
        if self.R is not None:
            roll = math.atan2(self.R[2, 1], self.R[2, 2])
            pitch = math.asin(max(-1.0, min(1.0, -self.R[2, 0])))
        qw, qx, qy, qz = _quat_rpy(roll, pitch, o.yaw)
        q = msg.pose.pose.orientation
        q.w, q.x, q.y, q.z = qw, qx, qy, qz
        msg.twist.twist.linear.x, msg.twist.twist.linear.y = float(o.v[0]), float(o.v[1])
        msg.twist.twist.angular.z = float(o.v[2])
        self.pub_odom.publish(msg)
        if self.tf is not None:
            tf = TransformStamped()
            tf.header = msg.header
            tf.child_frame_id = "base_link"
            tf.transform.translation.x, tf.transform.translation.y = o.x, o.y
            tf.transform.rotation = msg.pose.pose.orientation
            self.tf.sendTransform(tf)


def _quat_rpy(r: float, p: float, y: float) -> tuple[float, float, float, float]:
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def main():
    rclpy.init()
    node = OdometryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
