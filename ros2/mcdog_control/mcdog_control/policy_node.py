"""Run the robot: stand up, walk with the RL policy, sit down.

Subscribes  /joint_states (sensor_msgs/JointState)   from servo_bridge
            /imu/data     (sensor_msgs/Imu)          from imu_bno055
            /cmd_vel      (geometry_msgs/Twist)      from teleop / nav / web app
            ~/emote       (std_msgs/String)          emote name (config/emotes, saved emotes)
            ~/pose        (sensor_msgs/JointState)   pose editor targets (pose mode, from stand)
            /estop        (std_msgs/Bool, latched)   from servo_bridge: true -> stop, refuse everything else
Publishes   /joint_commands (sensor_msgs/JointState) position targets
            ~/mode          (std_msgs/String)          idle | stand | walk | emote:<name> | ...
            ~/policy        (std_msgs/String)          walking policy in use: main | fallback
            ~/deploy        (std_msgs/String, latched) deploy.yaml of the main walking policy ("" = none)
Services    ~/stand ~/walk ~/sit ~/stop ~/recover (std_srvs/Trigger)
Calls       servo_bridge/enable (std_srvs/SetBool)

Parameters  deploy: path to deploy.yaml exported by sim/isaaclab/scripts/play.py. Settable at runtime
                while idle (web app test settings): loads that policy (policy.onnx next to it),
                the latched ~/deploy topic carries the path in use
            policy: path to policy.onnx (default: next to deploy.yaml)
            recovery_deploy / recovery_policy: the same for the getting-up policy
                (Mcdog-Recovery-v0). With it a fall while walking, ~/recover and ~/stand while
                lying tilted run the recovery policy instead of switching the torque off.
            fallback_deploy / fallback_policy: a walking policy WITHOUT IMU inputs (e.g. Fast-NoImu).
                No imu/data for imu_timeout s -> walking switches to it (also mid-stride) instead
                of stopping; IMU back for imu_switch_back s -> back to the main policy.
Without a policy the node can still stand and sit (useful for first tests).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from mcdog.config import load_config
from mcdog.controller import Controller, Mode
from mcdog.emotes import EmoteError, EmoteLibrary
from mcdog.policy import DeploySpec, OnnxPolicy, RobotObservation, quat_to_matrix, rpy_to_matrix

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        self.declare_parameter("config", "")
        self.declare_parameter("deploy", "")
        self.declare_parameter("policy", "")
        self.declare_parameter("recovery_deploy", "")
        self.declare_parameter("recovery_policy", "")
        self.declare_parameter("fallback_deploy", "")
        self.declare_parameter("fallback_policy", "")
        self.declare_parameter("imu_switch_back", 2.0)  # s of IMU data again before the main policy returns
        self.declare_parameter("max_tilt_deg", 60.0)
        self.declare_parameter("cmd_timeout", 0.5)
        self.declare_parameter("imu_timeout", 0.2)  # s without imu/data while walking -> stop walking
        # rad/s the joints follow ~/pose targets; tools/gain_sweep.py raises it for its sine sweeps
        self.declare_parameter("pose_rate", 1.5)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        self.cfg = load_config(p("config") or None)
        spec, policy, self.cmd_ranges = self._load_walk_policy(p("deploy"), p("policy"))
        if spec is None:
            self.get_logger().warn("no deploy.yaml given: stand/sit only")
        rec_spec = rec_policy = None
        if p("recovery_deploy"):
            rec_spec = DeploySpec.load(p("recovery_deploy"))
            if not rec_spec.uses_imu:
                raise RuntimeError("the recovery policy needs IMU inputs (projected_gravity)")
            onnx = Path(p("recovery_policy") or Path(p("recovery_deploy")).with_name("policy.onnx"))
            rec_policy = OnnxPolicy(onnx)
            self.get_logger().info(f"recovery policy {onnx} ({rec_spec.obs_dim} obs)")
        fb_spec = fb_policy = None
        if p("fallback_deploy"):
            fb_spec = DeploySpec.load(p("fallback_deploy"))
            if fb_spec.uses_imu:
                raise RuntimeError("the fallback walking policy must not use the IMU (train e.g. Fast-NoImu)")
            if spec is not None and fb_spec.joint_names != spec.joint_names:
                raise RuntimeError("main and fallback policy have different joint orders")
            onnx = Path(p("fallback_policy") or Path(p("fallback_deploy")).with_name("policy.onnx"))
            fb_policy = OnnxPolicy(onnx)
            self.get_logger().info(f"fallback policy without IMU {onnx} ({fb_spec.obs_dim} obs)")
        self.ctrl = Controller(self.cfg, spec, policy, max_tilt=math.radians(p("max_tilt_deg")),
                               recovery_spec=rec_spec, recovery_policy=rec_policy,
                               fallback_spec=fb_spec, fallback_policy=fb_policy, pose_rate=p("pose_rate"))
        self.add_on_set_parameters_callback(self._on_params)
        self.add_on_set_parameters_callback(self._on_deploy_param)
        self.estop = False
        dt = spec.control_dt if spec else 1.0 / float(self.cfg.raw["control"]["rate"])
        self.dt = dt

        imu = self.cfg.raw["imu"]
        self.R_base_imu = rpy_to_matrix(imu.get("rpy", [0, 0, 0]))
        self.q: dict[str, float] = {}
        self.dq: dict[str, float] = {}
        self.ang_vel = np.zeros(3)
        self.R_world_base = np.eye(3)
        self.cmd = np.zeros(3)
        self.cmd_stamp = 0.0
        self.have_imu = False
        self.imu_stamp = 0.0
        self.imu_lost = False
        self.imu_back_t = 0.0   # when imu/data (re)started

        self.create_subscription(JointState, "joint_states", self.on_joint_states, qos_profile_sensor_data)
        self.create_subscription(Imu, "imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.emotes = EmoteLibrary(self.cfg)
        self.create_subscription(String, "~/emote", self.on_emote, 10)
        self.create_subscription(JointState, "~/pose", self.on_pose, 10)
        self.create_subscription(Bool, "/estop", self.on_estop, LATCHED)
        self.pub_cmd = self.create_publisher(JointState, "joint_commands", qos_profile_sensor_data)
        self.pub_mode = self.create_publisher(String, "~/mode", 10)
        self.pub_policy = self.create_publisher(String, "~/policy", 10)
        self.pub_deploy = self.create_publisher(String, "~/deploy", LATCHED)
        self.pub_deploy.publish(String(data=p("deploy")))
        self.enable_cli = self.create_client(SetBool, "servo_bridge/enable")
        for name in ("stand", "walk", "sit", "stop", "recover"):
            self.create_service(Trigger, f"~/{name}", self._make_handler(name))
        self.create_timer(dt, self.step)
        self.get_logger().info(f"control loop at {1/dt:.0f} Hz, mode idle")

    def _on_params(self, params) -> SetParametersResult:
        for prm in params:
            if prm.name == "pose_rate":
                v = float(prm.value)
                if not 0.1 <= v <= 20.0:
                    return SetParametersResult(successful=False, reason=f"pose_rate {v} outside [0.1, 20] rad/s")
                self.ctrl.pose_rate = v
        return SetParametersResult(successful=True)

    def _load_walk_policy(self, deploy: str, onnx: str = ""):
        """(spec, policy, command_ranges) from deploy.yaml, (None, None, None) without one."""
        if not deploy:
            return None, None, None
        import yaml

        spec = DeploySpec.load(deploy)
        onnx = Path(onnx or Path(deploy).with_name("policy.onnx"))
        policy = OnnxPolicy(onnx)
        self.get_logger().info(f"policy {onnx} ({spec.obs_dim} obs -> {len(spec.joint_names)} actions)")
        return spec, policy, yaml.safe_load(Path(deploy).read_text()).get("command_ranges")

    def _on_deploy_param(self, params) -> SetParametersResult:
        """deploy set at runtime: load that walking policy (idle only, same control rate)."""
        for prm in params:
            if prm.name != "deploy":
                continue
            path = str(prm.value)
            if self.ctrl.mode != Mode.IDLE:
                return SetParametersResult(successful=False,
                                           reason=f"switch the policy only while idle (mode {self.ctrl.mode.value})")
            try:
                spec, policy, ranges = self._load_walk_policy(path)
            except Exception as e:  # noqa: BLE001 - missing file, broken yaml / onnx: keep the old one
                return SetParametersResult(successful=False, reason=f"cannot load {path}: {e}")
            if spec is not None and abs(spec.control_dt - self.dt) > 1e-9:
                return SetParametersResult(successful=False, reason=f"control_dt {spec.control_dt} differs from "
                                           f"the running loop ({self.dt}): restart mcdog with this policy")
            ok, text = self.ctrl.set_policy(spec, policy)
            if not ok:
                return SetParametersResult(successful=False, reason=text)
            self.cmd_ranges = ranges
            self.pub_deploy.publish(String(data=path))
            self.get_logger().warn(f"walking policy switched to {path or 'none'}")
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ inputs
    def on_joint_states(self, msg: JointState):
        self.q.update(zip(msg.name, msg.position))
        self.dq.update(zip(msg.name, msg.velocity))

    def on_imu(self, msg: Imu):
        o, w = msg.orientation, msg.angular_velocity
        R_world_imu = quat_to_matrix([o.w, o.x, o.y, o.z])
        self.R_world_base = R_world_imu @ self.R_base_imu.T
        self.ang_vel = self.R_base_imu @ np.array([w.x, w.y, w.z])
        if not self.have_imu or self.imu_lost:
            self.imu_back_t = self.now()
        self.have_imu = True
        self.imu_stamp = self.now()
        if self.imu_lost:
            self.imu_lost = False
            self.get_logger().info("IMU data back on imu/data")

    def on_cmd(self, msg: Twist):
        cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        if self.cmd_ranges:
            for i, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
                lo, hi = self.cmd_ranges[key]
                cmd[i] = min(max(cmd[i], lo), hi)
        self.cmd = cmd
        self.cmd_stamp = self.now()

    def on_estop(self, msg: Bool):
        if msg.data and not self.estop:
            self.ctrl.request("stop")
            self.get_logger().error("E-STOP (servo_bridge): idle, torque off, everything but stop refused")
        elif not msg.data and self.estop:
            self.get_logger().warn("E-STOP released")
        self.estop = bool(msg.data)

    def on_emote(self, msg: String):
        try:
            e = self.emotes.get(msg.data)
            e.validate(self.cfg)
        except EmoteError as err:
            self.get_logger().warn(f"emote {msg.data!r}: {err}")
            return
        ok, text = self.ctrl.request_emote(e.name, e.poses(self.cfg), [f.duration for f in e.keyframes],
                                           [f.hold for f in e.keyframes])
        (self.get_logger().info if ok else self.get_logger().warn)(text)

    def on_pose(self, msg: JointState):
        ok, text = self.ctrl.request_pose(dict(zip(msg.name, msg.position)))
        if not ok:
            self.get_logger().warn(text, throttle_duration_sec=2.0)

    def _make_handler(self, name):
        def handler(_req, resp):
            if self.estop and name != "stop":
                resp.success, resp.message = False, "E-STOP active - release it first"
                return resp
            if name == "recover" and not self.have_imu:
                resp.success, resp.message = False, "no IMU data on imu/data"
                return resp
            if name == "walk" and (not self.have_imu or self.imu_lost):
                if self.policy_uses_imu and self.ctrl.set_fallback(True):
                    self.get_logger().warn("no IMU data: walking with the fallback policy (no IMU)")
                if self.policy_uses_imu:
                    resp.success, resp.message = False, "no IMU data on imu/data"
                    return resp
                # a policy without IMU inputs walks anyway, but the tilt check sees no tilt
                self.get_logger().warn("no IMU data: walking without fall detection (max_tilt_deg)")
            resp.success, resp.message = self.ctrl.request(name)
            self.get_logger().info(resp.message)
            return resp
        return handler

    # -------------------------------------------------------------------- loop
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @property
    def policy_uses_imu(self) -> bool:
        return self.ctrl.spec is not None and self.ctrl.spec.uses_imu

    def check_imu(self, t: float) -> None:
        """No imu/data for ``imu_timeout`` s: error; walking switches to the fallback policy
        without IMU, or stops if there is none (the policy would run on frozen values and the
        tilt check would not see a fall). IMU back for ``imu_switch_back`` s: main policy again."""
        if (self.ctrl.using_fallback and self.have_imu and not self.imu_lost
                and t - self.imu_back_t >= self.get_parameter("imu_switch_back").value
                and self.ctrl.set_fallback(False)):
            self.get_logger().info("IMU data stable again: back to the main walking policy")
        if not self.have_imu or self.imu_lost:
            return
        age = t - self.imu_stamp
        if age < self.get_parameter("imu_timeout").value:
            return
        self.imu_lost = True
        walking = self.ctrl.mode == Mode.WALK
        if self.ctrl.mode == Mode.RECOVER:
            # the getting-up policy only knows which way is up from the IMU: frozen values would
            # make it push against the ground blindly. The robot is lying anyway: torque off
            self.ctrl.request("stop")
            self.get_logger().error(f"IMU LOST: no imu/data for {age:.2f} s - getting up stopped, torque off. "
                                    "Check the IMU wiring (I2C SDA/SCL, 3.3 V, GND)")
        elif self.policy_uses_imu and self.ctrl.set_fallback(True):
            what = "walking on with" if walking else "switched to"
            self.get_logger().error(f"IMU LOST: no imu/data for {age:.2f} s - {what} the fallback policy "
                                    "WITHOUT IMU, no fall detection. Check the IMU wiring (I2C SDA/SCL, 3.3 V, GND)")
        elif walking and self.policy_uses_imu:
            self.ctrl.request("stand")
            self.get_logger().error(f"IMU LOST: no imu/data for {age:.2f} s - walking stopped, holding the "
                                    "stand pose. Check the IMU wiring (I2C SDA/SCL, 3.3 V, GND)")
        else:
            self.get_logger().error(f"IMU LOST: no imu/data for {age:.2f} s - no fall detection. "
                                    "Check the IMU wiring (I2C SDA/SCL, 3.3 V, GND)")

    def step(self):
        if len(self.q) < len(self.cfg.joints):
            return
        t = self.now()
        cmd = self.cmd if t - self.cmd_stamp < self.get_parameter("cmd_timeout").value else np.zeros(3)
        self.check_imu(t)
        obs = RobotObservation(self.ang_vel, self.R_world_base, dict(self.q), dict(self.dq), cmd)
        out = self.ctrl.step(t, obs)
        if out.torque is not None and self.enable_cli.service_is_ready():
            self.enable_cli.call_async(SetBool.Request(data=out.torque))
        elif out.torque is not None:
            self.get_logger().error("servo_bridge/enable not available")
        if out.targets:
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(out.targets)
            msg.position = [float(v) for v in out.targets.values()]
            self.pub_cmd.publish(msg)
        mode = self.ctrl.mode.value
        if self.ctrl.emote_name:
            mode = f"emote:{self.ctrl.emote_name}"
        self.pub_mode.publish(String(data=mode))
        self.pub_policy.publish(String(data="fallback" if self.ctrl.using_fallback else "main"))


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
