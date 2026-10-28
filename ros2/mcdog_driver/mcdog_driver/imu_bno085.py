"""BNO085 IMU (I2C) -> sensor_msgs/Imu on /imu/data, frame ``imu_link``.

Orientation is the BNO085 *game rotation vector* (gyro + accelerometer, no
magnetometer: no yaw jumps near the servos' magnets; yaw drifts slowly, the
policy only uses tilt). ``fake:=true`` publishes a level, motionless IMU for
testing without the sensor.

    pip install adafruit-circuitpython-bno08x adafruit-blinka
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from mcdog.config import load_config


class Bno085Node(Node):
    def __init__(self):
        super().__init__("imu_bno085")
        self.declare_parameter("config", "")
        self.declare_parameter("fake", False)
        cfg = load_config(self.get_parameter("config").value or None)
        imu = cfg.raw["imu"]
        self.frame = imu.get("frame", "imu_link")
        self.fake = bool(self.get_parameter("fake").value)
        if not self.fake:
            import board
            import busio
            from adafruit_bno08x import (
                BNO_REPORT_ACCELEROMETER,
                BNO_REPORT_GAME_ROTATION_VECTOR,
                BNO_REPORT_GYROSCOPE,
            )
            from adafruit_bno08x.i2c import BNO08X_I2C

            i2c = busio.I2C(board.SCL, board.SDA, frequency=400_000)
            self.bno = BNO08X_I2C(i2c, address=int(imu.get("i2c_address", 0x4A)))
            for feature in (BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER):
                self.bno.enable_feature(feature)
        self.pub = self.create_publisher(Imu, "imu/data", qos_profile_sensor_data)
        self.create_timer(1.0 / float(imu.get("rate", 100)), self.step)
        self.get_logger().info(f"BNO085 {'(fake) ' if self.fake else ''}publishing imu/data in {self.frame}")

    def step(self):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame
        if self.fake:
            msg.orientation.w = 1.0
            msg.linear_acceleration.z = 9.81
        else:
            try:
                qx, qy, qz, qw = self.bno.game_quaternion
                gx, gy, gz = self.bno.gyro
                ax, ay, az = self.bno.acceleration
            except Exception as e:  # noqa: BLE001 - I2C hiccups happen, skip the sample
                self.get_logger().warn(f"BNO085 read failed: {e}", throttle_duration_sec=1.0)
                return
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = qx, qy, qz, qw
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gx, gy, gz
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = ax, ay, az
        msg.orientation_covariance[0] = msg.orientation_covariance[4] = msg.orientation_covariance[8] = 1e-3
        msg.angular_velocity_covariance[0] = msg.angular_velocity_covariance[4] = \
            msg.angular_velocity_covariance[8] = 1e-4
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = Bno085Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
