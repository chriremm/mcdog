"""BNO055 IMU -> sensor_msgs/Imu on /imu/data, frame ``imu_link``.

IMUPLUS fusion (gyro + accelerometer, no magnetometer: no heading jumps near the servos'
magnets; yaw drifts slowly, the policy only uses tilt and angular rate). ``fake:=true``
publishes a level, motionless IMU for testing without the sensor.

Robust by design (docs/imu-issue.md):
  * UART by default (config/robot.yaml -> imu.interface), no I2C clock stretching; one burst
    read per sample (mcdog.bno055), ~200 samples/s possible
  * the sensor is read in a background thread (mcdog.bno055.ImuReader); the timer here only
    publishes the latest sample, so a blocking or failing read never stops publishing
  * every message carries the time of its read; a sample is published once, so a stall shows
    up as a gap on /imu/data (the policy node's imu_timeout catches it), never as frozen data
  * no valid sample for 0.1 s: the reader opens and sets up the sensor again
"""
from __future__ import annotations

import time

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu

from mcdog.bno055 import ImuReader, open_from_config
from mcdog.config import load_config


class Bno055Node(Node):
    def __init__(self):
        super().__init__("imu_bno055")
        self.declare_parameter("config", "")
        self.declare_parameter("fake", False)
        cfg = load_config(self.get_parameter("config").value or None)
        imu = cfg.raw["imu"]
        self.frame = imu.get("frame", "imu_link")
        self.fake = bool(self.get_parameter("fake").value)
        self.rate = float(imu.get("rate", 100))
        self.pub = self.create_publisher(Imu, "imu/data", qos_profile_sensor_data)
        self.reader = None
        self.last_t = None
        self.lost_since = None
        self.started = time.monotonic()
        if not self.fake:
            log = {"warn": lambda m: self.get_logger().warn(m, throttle_duration_sec=1.0),
                   "error": lambda m: self.get_logger().error(m, throttle_duration_sec=1.0)}
            self.reader = ImuReader(lambda: open_from_config(imu), rate=self.rate,
                                    reopen_after=float(imu.get("reopen_after", 0.1)),
                                    log=lambda level, m: log.get(level, log["warn"])(m),
                                    stamp=lambda: self.get_clock().now().nanoseconds).start()
        self.create_timer(1.0 / self.rate, self.step)
        self.create_timer(5.0, self.report)
        where = "fake" if self.fake else f"{imu.get('interface', 'uart')} " + (
            imu.get("uart_port", "/dev/ttyAMA2") if imu.get("interface", "uart") == "uart" else
            f"0x{int(imu.get('i2c_address', 0x28)):02x}")
        self.get_logger().info(f"BNO055 ({where}) publishing imu/data in {self.frame} at {self.rate:.0f} Hz")

    def step(self):
        msg = Imu()
        msg.header.frame_id = self.frame
        if self.fake:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.orientation.w = 1.0
            msg.linear_acceleration.z = 9.81
        else:
            s = self.reader.latest()
            if s is None or s.t == self.last_t:
                self._check_lost(s)
                return   # nothing new: publish nothing rather than an old sample again
            if self.lost_since is not None:
                self.get_logger().info(f"IMU data back after {time.monotonic() - self.lost_since:.2f} s")
                self.lost_since = None
            self.last_t = s.t
            msg.header.stamp = Time(nanoseconds=s.stamp_ns).to_msg() if s.stamp_ns else \
                self.get_clock().now().to_msg()
            (msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z) = s.quat_wxyz
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = s.gyro
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = s.accel
        msg.orientation_covariance[0] = msg.orientation_covariance[4] = msg.orientation_covariance[8] = 1e-3
        msg.angular_velocity_covariance[0] = msg.angular_velocity_covariance[4] = \
            msg.angular_velocity_covariance[8] = 1e-4
        self.pub.publish(msg)

    def _check_lost(self, s):
        if time.monotonic() - self.started < 2.0:
            return   # the sensor and its fusion are still starting (setup restarts the fusion)
        age = time.monotonic() - (s.t if s else 0.0) if s else None
        if (s is None or age > 0.2) and self.lost_since is None:
            self.lost_since = time.monotonic()
            self.get_logger().error("IMU LOST: no new sample" + (f" for {age:.2f} s" if age else " yet") +
                                    " - check the IMU wiring and imu.interface / uart_port in robot.yaml")

    def report(self):
        if self.reader and (self.reader.errors or self.reader.reopens):
            self.get_logger().info(f"BNO055 reader: {self.reader.errors} failed reads, "
                                   f"{self.reader.reopens} re-setups since start", throttle_duration_sec=60.0)

    def destroy_node(self):
        if self.reader:
            self.reader.stop()
        try:
            super().destroy_node()
        except Exception:  # noqa: BLE001 - shutting down on SIGINT, the context may already be gone
            pass


def main():
    rclpy.init()
    node = Bno055Node()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
