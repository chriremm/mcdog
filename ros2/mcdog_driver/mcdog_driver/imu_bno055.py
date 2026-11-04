"""BNO055 IMU -> sensor_msgs/Imu on /imu/data, frame ``imu_link``.

Runs the BNO055 in IMUPLUS fusion mode (gyro + accelerometer, no
magnetometer: no heading jumps near the servos' magnets; yaw drifts slowly,
the policy only uses tilt and angular rate). ``fake:=true`` publishes a
level, motionless IMU for testing without the sensor.

    pip install adafruit-circuitpython-bno055 adafruit-blinka

Interface (config/robot.yaml -> imu): I2C at 0x28 by default. The BNO055
stretches the I2C clock; if reads fail on the Raspberry Pi, switch to
``interface: uart`` (PS1 high on the breakout, TX/RX to the Pi UART).
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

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
        if not self.fake:
            self.bno = self._open(imu)
        self.pub = self.create_publisher(Imu, "imu/data", qos_profile_sensor_data)
        self.failures = 0  # consecutive failed reads
        self.create_timer(1.0 / float(imu.get("rate", 100)), self.step)
        self.get_logger().info(f"BNO055 {'(fake) ' if self.fake else ''}publishing imu/data in {self.frame}")

    def _open(self, imu: dict):
        import adafruit_bno055

        if imu.get("interface", "i2c") == "uart":
            import serial

            bno = adafruit_bno055.BNO055_UART(serial.Serial(imu.get("uart_port", "/dev/ttyAMA0"), 115200))
        else:
            import board
            import busio

            i2c = busio.I2C(board.SCL, board.SDA)
            bno = adafruit_bno055.BNO055_I2C(i2c, address=int(imu.get("i2c_address", 0x28)))
        modes = {"IMUPLUS": adafruit_bno055.IMUPLUS_MODE, "NDOF": adafruit_bno055.NDOF_MODE}
        bno.mode = modes[imu.get("mode", "IMUPLUS")]
        self.get_logger().info(f"BNO055 calibration (sys, gyro, accel, mag): {bno.calibration_status} "
                               "- keep the robot still for a few seconds to calibrate the gyro")
        return bno

    def step(self):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame
        if self.fake:
            msg.orientation.w = 1.0
            msg.linear_acceleration.z = 9.81
        else:
            try:
                qw, qx, qy, qz = self.bno.quaternion   # BNO055 order: w, x, y, z
                gx, gy, gz = self.bno.gyro             # rad/s
                ax, ay, az = self.bno.acceleration     # m/s^2, includes gravity
            except Exception as e:  # noqa: BLE001 - I2C hiccups happen, skip the sample
                self.failures += 1
                if self.failures >= 20:  # 0.2 s at 100 Hz: not a hiccup any more
                    self.get_logger().error(f"IMU LOST: {self.failures} reads failed in a row ({e}) - "
                                            "check the BNO055 wiring (SDA/SCL, 3.3 V, GND)",
                                            throttle_duration_sec=1.0)
                else:
                    self.get_logger().warn(f"BNO055 read failed: {e}", throttle_duration_sec=1.0)
                return
            if self.failures >= 20:
                self.get_logger().info("IMU reads work again")
            self.failures = 0
            if None in (qw, qx, qy, qz, gx, gy, gz, ax, ay, az):
                return  # sensor not ready yet
            msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = qx, qy, qz, qw
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gx, gy, gz
            msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = ax, ay, az
        msg.orientation_covariance[0] = msg.orientation_covariance[4] = msg.orientation_covariance[8] = 1e-3
        msg.angular_velocity_covariance[0] = msg.angular_velocity_covariance[4] = \
            msg.angular_velocity_covariance[8] = 1e-4
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = Bno055Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
